"""
Taichi Spring-Mass Simulation System

GPU-accelerated spring-mass simulator for tetrahedral meshes using explicit
Euler integration.

Controls:
  B — start / pause progressive blade cut
  F — poke the top of the mesh downward
  C — one-shot cut at the plane defined by cut_plane_origin/normal (kept for testing)
  P — pause / resume physics simulation (cut still runs)

Progressive cutting (virtual-node algorithm):
  When B is pressed the mesh topology is split once along the cut plane.
  Intersection vertices on the cut plane are duplicated (one copy per half).
  Cutting springs (stiffness = k/2, rest length = 0) connect each pair of
  duplicated vertices so the mesh looks intact initially.
  Each frame, the blade cursor advances along blade_travel_dir at blade_speed
  m/s.  Cutting springs whose seam vertex lies behind the cursor are broken
  (stiffness -> 0) and the wound surface is progressively revealed.

Why per-spring stiffness:
  Breaking a cutting spring only requires setting its stiffness entry to 0 in
  the _sk numpy array.  No topology rebuild is needed per frame.  The Taichi
  spring-force kernel reads _sk via an ndarray parameter that is reuploaded
  to the GPU each substep — cheap for typical spring counts (< 200 k).

Why explicit Euler:
  The mesh starts at rest, so all springs are at their natural length and net
  force is zero.  Explicit Euler is perfectly stable at zero net force.
  dt_crit = 2*sqrt(m_vertex / k_effective).  With default params the safety
  margin is ~2-3x.
"""

import os
import sys

import taichi as ti
import numpy as np


# When True, suppresses the routine per-cut diagnostic prints that _cut_topology_physics,
# _split_crossed_tets, _extract_boundary_faces, and _filter_surface_faces produce.
# Progressive mode toggles this on around every per-frame rebuild so the
# interactive log stays readable. Toggled off elsewhere for one-shot cuts
# where those prints are the primary diagnostic.
_QUIET_CUT_LOGS: bool = False


def _log(*args, **kwargs):
    """Print gated on _QUIET_CUT_LOGS. Used for per-cut diagnostic lines
    that flood the interactive log in progressive mode."""
    if not _QUIET_CUT_LOGS:
        print(*args, **kwargs)

import OpenGL.GL as gl

# Taichi is initialised once in tetcut/__init__.py, which always runs before
# this module is imported, so no ti.init call belongs here.

# ---------------------------------------------------------------------------
# Physics engine
# ---------------------------------------------------------------------------

@ti.data_oriented
class _SpringMassSimulator:
    """
    Explicit Euler spring-mass simulator with per-spring stiffness.

    Positions and velocities live in fixed-size Taichi fields (GPU resident).
    Springs are numpy arrays passed as ndarray params to the kernel so they
    can be extended or zeroed cheaply after topology / cutting events.
    """

    def __init__(self, vertices: np.ndarray, tetrahedra: np.ndarray,
                 fixed_mask: np.ndarray, stiffness: float,
                 gravity: np.ndarray,
                 total_mass: float = None,
                 per_vertex_mass: np.ndarray = None):
        N = len(vertices)
        self._stiffness = float(stiffness)
        self._gravity   = gravity.astype(np.float32)

        self.positions  = ti.Vector.field(3, dtype=ti.f32, shape=N)
        self.velocities = ti.Vector.field(3, dtype=ti.f32, shape=N)
        self._forces    = ti.Vector.field(3, dtype=ti.f32, shape=N)
        self._masses    = ti.field(dtype=ti.f32, shape=N)
        self._fixed     = ti.field(dtype=ti.i32, shape=N)

        self.positions.from_numpy(vertices.astype(np.float32))
        self.velocities.fill(0)
        self._forces.fill(0)
        if per_vertex_mass is not None:
            self._masses.from_numpy(per_vertex_mass.astype(np.float32))
        else:
            self._masses.from_numpy(np.full(N, total_mass / N, dtype=np.float32))
        self._fixed.from_numpy(fixed_mask.astype(np.int32))

        self._sa, self._sb, self._sr = _build_springs(vertices, tetrahedra)
        # Per-spring stiffness — allows cutting springs to be zeroed individually.
        self._sk = np.full(len(self._sa), self._stiffness, dtype=np.float32)

    def rebuild_springs(self, new_tetrahedra: np.ndarray):
        """Swap in a new spring network after a topology change (one-shot cut)."""
        pos = self.positions.to_numpy()
        self._sa, self._sb, self._sr = _build_springs(pos, new_tetrahedra)
        self._sk = np.full(len(self._sa), self._stiffness, dtype=np.float32)
        print(f"[Taichi] Spring network rebuilt: {len(self._sa):,} springs")

    def extend_springs(self,
                       sa_new: np.ndarray,
                       sb_new: np.ndarray,
                       sr_new: np.ndarray,
                       sk_new: np.ndarray) -> int:
        """
        Append new springs to the spring network.
        Returns the index of the first appended spring (used to track cutting
        spring positions in the array for later zeroing).
        """
        start = len(self._sa)
        self._sa = np.concatenate([self._sa, sa_new.astype(np.int32)])
        self._sb = np.concatenate([self._sb, sb_new.astype(np.int32)])
        self._sr = np.concatenate([self._sr, sr_new.astype(np.float32)])
        self._sk = np.concatenate([self._sk, sk_new.astype(np.float32)])
        return start

    def step(self, dt: float, damping: float, spring_damp: float = 0.0, v_max: float = 10.0):
        self._clear_forces()
        self._spring_forces(self._sa, self._sb, self._sr, self._sk, float(spring_damp))
        self._integrate(float(dt), float(damping), self._gravity, float(v_max))

    # --- Taichi kernels ---

    @ti.kernel
    def _add_vel_scalar(self,
                        indices: ti.types.ndarray(dtype=ti.i32, ndim=1),
                        dx: ti.f32, dy: ti.f32, dz: ti.f32):
        """Add (dx,dy,dz) to velocity[i] for each i in indices — no CPU sync needed."""
        dv = ti.Vector([dx, dy, dz])
        for k in range(indices.shape[0]):
            j = indices[k]
            self.velocities[j] += dv

    @ti.kernel
    def _clear_forces(self):
        for i in self._forces:
            self._forces[i] = ti.Vector([0.0, 0.0, 0.0])

    @ti.kernel
    def _spring_forces(self,
                       sa:          ti.types.ndarray(dtype=ti.i32, ndim=1),
                       sb:          ti.types.ndarray(dtype=ti.i32, ndim=1),
                       sr:          ti.types.ndarray(dtype=ti.f32, ndim=1),
                       sk:          ti.types.ndarray(dtype=ti.f32, ndim=1),
                       spring_damp: ti.f32):
        for s in range(sa.shape[0]):
            a  = sa[s]
            b  = sb[s]
            pa = self.positions[a]
            pb = self.positions[b]
            d  = pb - pa
            length = d.norm()
            if length > 1e-8:
                spring_dir = d / length
                # Hooke's law
                f_spring = sk[s] * (length - sr[s])
                # Spring damping: opposes relative velocity along the spring axis.
                # Prevents overshoot/oscillation without slowing unrelated motion.
                v_rel = (self.velocities[b] - self.velocities[a]).dot(spring_dir)
                f = (f_spring + spring_damp * v_rel) * spring_dir
                self._forces[a] += f
                self._forces[b] -= f

    @ti.kernel
    def _integrate(self,
                   dt:       ti.f32,
                   damping:  ti.f32,
                   gravity:  ti.types.ndarray(dtype=ti.f32, ndim=1),
                   v_max:    ti.f32):
        grav = ti.Vector([gravity[0], gravity[1], gravity[2]])
        for i in self.positions:
            if self._fixed[i] == 0:
                acc = self._forces[i] / self._masses[i] + grav
                v = self.velocities[i] * (1.0 - damping * dt) + acc * dt
                # Clamp speed so vertices cannot travel far enough in one step
                # to cross over neighbours, regardless of impulse magnitude.
                speed = v.norm()
                if speed > v_max:
                    v = v * (v_max / speed)
                self.velocities[i] = v
                self.positions[i] += v * dt


# ---------------------------------------------------------------------------
# One-shot cut helpers
# ---------------------------------------------------------------------------

def _split_crossed_tets(tetrahedra: np.ndarray,
                         positions:  np.ndarray,
                         signed_dist: np.ndarray,
                         surface_tet_indices: set = None,
                         split_mask: np.ndarray = None,
                         snap_dist: float = 0.0,
                         surface_verts: np.ndarray = None):
    """
    Split tetrahedra that straddle the cut plane by inserting new vertices
    exactly at edge-plane intersections.

    Handles:
      1+3 (1 above, 3 below): 1 above-tet + 3-tet prism for below
      3+1 (3 above, 1 below): symmetric
      2+2 (2 above, 2 below): 3 tets on each side using quad diagonal

    surface_tet_indices: set of original tet indices that have at least one
      face in the original outer surface.  When provided, collar faces from
      crossing tets NOT in this set are collected in phantom_above_face_keys
      (sorted 3-tuples) so the caller can mark them for debugging / filtering.

    split_mask: optional bool array of shape (len(tetrahedra),). For crossing
      tets, True means split as usual, False means keep the tet intact as a
      4-vert tet spanning the plane (returned in `unsplit_cross`). Used by
      progressive cutting to defer splits until the blade reaches each tet.
      Non-crossing tets ignore the mask. When None, all crossing tets split.

    Returns:
        new_positions            (N_new, 3)
        above_tets               (M, 4)   crossing-splits + all above-non-crossing
        below_tets               (K, 4)   crossing-splits + all below-non-crossing
        inter_data               list of (new_idx, vi, vj, t)
        phantom_above_face_keys  set of sorted int-triple keys for collar faces
                                 originating from non-surface crossing tets
        unsplit_cross            (U, 4)   crossing tets whose split_mask=False;
                                          kept as original 4-vert tets (not
                                          remapped by the caller's seam-dup)
    """
    ext_positions: list = [p for p in positions]
    edge_cache:    dict = {}
    inter_data:    list = []
    above_list:    list = []   # only crossing-tet sub-tets; non-crossing stitched in below
    below_list:    list = []
    above_parent:  list = []   # parent pristine tet idx for each above_list entry
    below_parent:  list = []   # parent pristine tet idx for each below_list entry
    unsplit_list:  list = []   # crossing tets deferred by split_mask (Phase 1b)
    unsplit_parent: list = []
    phantom_above_face_keys: set = set()
    snap_stats: dict = {'n': 0, 'verts': set(), 'held': 0}

    tet_dists  = signed_dist[tetrahedra]
    above_mask = np.all(tet_dists >= 0, axis=1)
    below_mask = np.all(tet_dists <= 0, axis=1)

    # Keep non-crossing tets as numpy arrays. The crossing-tet split loop below
    # appends to above_list/below_list; we concatenate at the end. Skipping the
    # tolist() round trip on these (often 100k+ rows) avoids ~100ms.
    above_nocross = tetrahedra[above_mask]
    below_nocross = tetrahedra[below_mask]

    def iv(vi: int, vj: int) -> int:
        key = (min(vi, vj), max(vi, vj))
        if key not in edge_cache:
            di, dj = float(signed_dist[vi]), float(signed_dist[vj])
            t      = di / (di - dj)
            # SNAP. A crossing that lands a hair from an endpoint inserts a
            # vertex on top of one that already exists, and the sub-tets built
            # on it are needles: not small in VOLUME, so the sliver cull never
            # sees them, but badly shaped, which is what makes a mesh of big
            # tets with a few needles deform awkwardly. Reusing the endpoint
            # instead stops them being created.
            #
            # The cache is keyed by edge, so every tet sharing this edge gets
            # the same answer and the topology stays consistent.
            #
            # THE TEST IS A DISTANCE TO THE PLANE, NOT A FRACTION OF THE EDGE.
            # It used to be `t <= tol or t >= 1 - tol`, a fraction of the edge
            # parameter, and that is the wrong quantity. Both Steinemann et
            # al. and Nienhuys compare the vertex's distance to the cutting
            # surface. The two differ exactly where it costs most: a long edge
            # lying nearly parallel to the plane passes a fractional test while
            # its endpoint sits far off the plane, which is the largest
            # possible displacement. Since |di| and |dj| ARE those distances,
            # the honest test is on them. snap_dist is absolute, in world
            # units; the caller derives it from the mesh so the knob stays
            # dimensionless.
            #
            # THE GATE IS ON THE VERTEX, NOT THE EDGE. It used to hold back any
            # edge belonging to a boundary face, which is not the same set as
            # "edges that can reach a surface vertex": a chord running through
            # the interior between two surface vertices belongs to no boundary
            # face, so it snapped, and on the bunny a third of all snap targets
            # were reached that way. A surface vertex must never be snapped,
            # because the cut surface it would then sit on is the outside of
            # the model: that is where the cut meets the air, and its detail,
            # slivers included, is wanted exactly as the plane cuts it. Gating
            # on the target subsumes the old edge rule, since a boundary face's
            # edge has two surface endpoints and neither can now be chosen, and
            # it keeps the snap out of the rim-keyed rendering paths (disc
            # split, CollarFilter) more strongly than before: an interior
            # vertex belongs to no boundary face at all.
            if snap_dist > 0.0:
                # di and dj have opposite signs across a crossed edge, so the
                # smaller magnitude is the nearer endpoint.
                hit = int(vi) if abs(di) <= abs(dj) else int(vj)
                if min(abs(di), abs(dj)) <= snap_dist:
                    if surface_verts is not None and surface_verts[hit]:
                        snap_stats['held'] += 1
                    else:
                        snap_stats['n'] += 1
                        snap_stats['verts'].add(hit)
                        # No new vertex and no inter_data row: downstream code
                        # counts INTER vertices from that list.
                        edge_cache[key] = (hit, vi, vj,
                                           0.0 if hit == vi else 1.0)
                        return hit
            pos    = positions[vi] * (1.0 - t) + positions[vj] * t
            nid    = len(ext_positions)
            ext_positions.append(pos.astype(np.float32))
            edge_cache[key] = (nid, vi, vj, t)
            inter_data.append((nid, vi, vj, t))
        return edge_cache[key][0]

    def _add_phantom_keys(faces):
        for f in faces:
            phantom_above_face_keys.add(tuple(sorted(f)))

    for idx in np.where(~above_mask & ~below_mask)[0]:
        # Progressive cut: crossing tets whose split_mask is False stay intact
        # as 4-vert tets spanning the plane -- they mechanically hold the two
        # halves together until the blade schedule triggers their split.
        if split_mask is not None and not split_mask[idx]:
            unsplit_list.append(tetrahedra[idx].tolist())
            unsplit_parent.append(int(idx))
            continue

        verts = tetrahedra[idx]
        dists = signed_dist[verts]

        av  = [int(verts[i]) for i in range(4) if dists[i] >= 0]
        bv  = [int(verts[i]) for i in range(4) if dists[i] <  0]
        n_a = len(av)
        is_surface = surface_tet_indices is None or int(idx) in surface_tet_indices
        idx_int = int(idx)

        if n_a == 1:
            a, b0, b1, b2 = av[0], bv[0], bv[1], bv[2]
            p0, p1, p2    = iv(a, b0), iv(a, b1), iv(a, b2)
            above_list.append([a, p0, p1, p2])
            above_parent.append(idx_int)
            below_list += [[b0, b1, b2, p0],
                           [b1, b2, p0, p1],
                           [b2, p0, p1, p2]]
            below_parent += [idx_int, idx_int, idx_int]
            if not is_surface:
                _add_phantom_keys([[a,p0,p1],[a,p0,p2],[a,p1,p2]])

        elif n_a == 3:
            a0, a1, a2, b = av[0], av[1], av[2], bv[0]
            p0, p1, p2    = iv(a0, b), iv(a1, b), iv(a2, b)
            below_list.append([b, p0, p1, p2])
            below_parent.append(idx_int)
            above_list += [[a0, a1, a2, p0],
                           [a1, a2, p0, p1],
                           [a2, p0, p1, p2]]
            above_parent += [idx_int, idx_int, idx_int]
            if not is_surface:
                _add_phantom_keys([
                    [a0,a1,p0],[a0,a2,p0],
                    [a1,a2,p1],[a1,p0,p1],
                    [a2,p0,p2],[a2,p1,p2],
                ])

        else:   # 2+2
            a0, a1 = av[0], av[1]
            b0, b1 = bv[0], bv[1]
            p00, p01 = iv(a0, b0), iv(a0, b1)
            p10, p11 = iv(a1, b0), iv(a1, b1)
            above_list += [[a0, p00, p01, p11],
                           [a1, p00, p10, p11],
                           [a0, a1,  p00, p11]]
            above_parent += [idx_int, idx_int, idx_int]
            below_list += [[b1, p00, p01, p11],
                           [b0, p00, p10, p11],
                           [b0, b1,  p00, p11]]
            below_parent += [idx_int, idx_int, idx_int]
            if not is_surface:
                _add_phantom_keys([
                    [a0,p00,p01],[a0,p01,p11],
                    [a1,p00,p10],[a1,p10,p11],
                    [a0,a1,p00],[a0,a1,p11],
                ])

    # A snap collapses an edge of the template, so any sub-tet that named both
    # the endpoint and the crossing on that edge now names the same vertex
    # twice and has exactly zero volume. Those rows are dropped here rather
    # than left for the volume cull: the cull runs on the END state and is
    # tuned to a threshold, while these are degenerate by construction and
    # would make _init_tet_data invert a singular rest shape.
    #
    # The parent lists are appended in lockstep with the tet lists, so they
    # are filtered with the same mask or every parent after the first drop
    # points at the wrong pristine tet.
    if snap_stats['n'] > 0:
        def _drop_degenerate(rows, parents, side):
            if not rows:
                return rows, parents
            arr = np.asarray(rows, dtype=np.int64)
            # A row is degenerate iff it names a vertex twice. Sorting each row
            # puts any repeat in adjacent columns, so the whole test is one
            # comparison. The obvious `len(set(row)) == 4` per row is a Python
            # loop building a set per element: 127 ms per 60k rows against 6 ms
            # vectorised, over every sub-tet of every split tet.
            _s = np.sort(arr, axis=1)
            keep = (_s[:, 1:] != _s[:, :-1]).all(axis=1)
            n_drop = int((~keep).sum())
            if n_drop:
                print(f"[Snap] dropped {n_drop} degenerate {side} sub-tet(s) "
                      f"collapsed by snapping", flush=True)
            return ([rows[i] for i in np.where(keep)[0]],
                    [parents[i] for i in np.where(keep)[0]])

        above_list, above_parent = _drop_degenerate(
            above_list, above_parent, 'above')
        below_list, below_parent = _drop_degenerate(
            below_list, below_parent, 'below')
    if snap_stats['n'] > 0 or snap_stats['held'] > 0:
        print(f"[Snap] {snap_stats['n']} crossing(s) snapped onto "
              f"{len(snap_stats['verts'])} interior vertices within "
              f"{snap_dist:.5f} of the plane; {snap_stats['held']} crossing(s) "
              f"were close enough but landed on a SURFACE vertex and were "
              f"held back, so the model's outside is untouched", flush=True)

    new_pos       = np.array(ext_positions, dtype=np.float32)
    above_cross   = (np.array(above_list, dtype=np.int32)
                     if above_list else np.zeros((0, 4), dtype=np.int32))
    below_cross   = (np.array(below_list, dtype=np.int32)
                     if below_list else np.zeros((0, 4), dtype=np.int32))
    above_arr     = np.vstack([above_nocross.astype(np.int32), above_cross])
    below_arr     = np.vstack([below_nocross.astype(np.int32), below_cross])
    unsplit_cross = (np.array(unsplit_list, dtype=np.int32)
                     if unsplit_list else np.zeros((0, 4), dtype=np.int32))

    # Parent pristine tet index per row. For non-crossing tets it's their own
    # pristine index; for crossing sub-tets it's the pristine tet they came
    # from; for unsplit_cross it's their pristine index.
    above_parent_arr = np.concatenate([
        np.where(above_mask)[0].astype(np.int32),
        np.asarray(above_parent, dtype=np.int32),
    ])
    below_parent_arr = np.concatenate([
        np.where(below_mask)[0].astype(np.int32),
        np.asarray(below_parent, dtype=np.int32),
    ])
    unsplit_parent_arr = np.asarray(unsplit_parent, dtype=np.int32)

    # snapped_verts is what the caller projects onto the cut plane. It is
    # returned rather than moved here because the split's own classification
    # reads signed_dist, which is computed once from the ORIGINAL positions:
    # moving a vertex mid-split would leave the geometry and the topology
    # disagreeing about which side it is on.
    return (new_pos, above_arr, below_arr, inter_data, phantom_above_face_keys,
            unsplit_cross, above_parent_arr, below_parent_arr,
            unsplit_parent_arr,
            np.array(sorted(snap_stats['verts']), dtype=np.int32))


def _cut_topology_physics(
        current_tets:    np.ndarray,
        positions:       np.ndarray,
        velocities:      np.ndarray,
        masses:          np.ndarray,
        fixed:           np.ndarray,
        stiffness:       float,
        gravity:         np.ndarray,
        origin:          np.ndarray,
        normal:          np.ndarray,
        build_simulator: bool = True,
        blade_dir:       np.ndarray = None,
        split_mask:      np.ndarray = None,
        snap_tol:        float = 0.0,
        snap_move:       bool  = True):
    """
    Pure topology-change computation — no Component dependency.

    Splits tetrahedra along the cut plane, duplicates seam vertices, and
    rebuilds the spring-mass simulator.  Used by both the ECS wrapper
    (_cut_topology) and SpringMassMethod.setup_cut().

    Returns
    -------
    (new_sim, final_pos, final_vel, final_mass, final_fixed,
     all_tets, n_orig, n_split, shared_list, remap, inter_data, orig_surf_set)
    or None if the cut plane does not divide the mesh.
    """
    signed_dist  = (positions - origin) @ normal

    # --- Original outer surface set (to detect interior-exposed faces later) ---
    face_combos = np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]], dtype=np.int32)
    all_orig_f  = current_tets[:, face_combos].reshape(-1, 3)
    all_orig_s  = np.sort(all_orig_f, axis=1)
    # Pack each (a, b, c) into one int64 (21 bits per slot -- safe for any mesh
    # with <2M verts) so unique runs on a 1D array. axis=0 on 2D is ~10x slower.
    assert int(all_orig_s.max()) < (1 << 21), "vertex index too large to pack"
    _keys_o = ((all_orig_s[:, 0].astype(np.int64) << 42)
             | (all_orig_s[:, 1].astype(np.int64) << 21)
             |  all_orig_s[:, 2].astype(np.int64))
    _, _inv, _cnt = np.unique(_keys_o, return_inverse=True, return_counts=True)
    orig_surf_set = {tuple(row) for row in all_orig_s[(_cnt == 1)[_inv]]}
    n_orig = len(positions)

    # --- Surface tet set: original tets with at least one face in orig_surf_set ---
    # Used by _split_crossed_tets to identify phantom collar faces from interior tets.
    # Vectorized: each row of all_orig_s comes from tet (i // 4), so the
    # boundary-face mask directly gives the set of tets with a surface face.
    _bnd_mask        = (_cnt == 1)[_inv]
    surface_tet_set  = set(int(t) for t in np.unique(np.where(_bnd_mask)[0] // 4))

    # --- Surface VERTEX mask, and the snap's absolute distance ---
    #
    # THE GATE IS ON THE VERTEX. An earlier version held back any edge
    # belonging to a boundary face. That protects edges ALONG the surface but
    # not the vertices ON it: a chord through the interior joining two surface
    # vertices is an edge of no boundary face, so it snapped, and its target
    # was a surface vertex. Measured on the bunny with a plane through the
    # centroid, 37 of 109 snap targets were surface vertices and every one was
    # reached that way. The mask is what iv() gates on, and it subsumes the
    # edge rule: both endpoints of a boundary face's edge are in it.
    #
    # THE THRESHOLD IS AN ABSOLUTE DISTANCE, because that is the quantity the
    # literature compares and a fraction of the edge is not. snap_tol stays
    # dimensionless for the caller and is scaled here by the median tet edge
    # length, so the same number means the same thing on any mesh. The median
    # is taken over edge INSTANCES rather than distinct edges: an interior edge
    # is then counted once per incident tet, which weights by valence, and a
    # median is robust to that while np.unique over 6 * n_tets rows is not
    # free on a 170k-element mesh.
    #
    # AND IT IS SAMPLED. The median over all 1,022,544 of the bunny's edge
    # instances measured 109 ms, and unlike the rest of this function that cost
    # does NOT shrink with split_mask: the setup_cut call, which splits nothing
    # at all in progressive mode, paid it in full. The function runs twice per
    # cut, once from setup_cut and once from the lazy full precompute, so that
    # was about 220 ms added to the cut's own lag spike. A strided sample of at
    # most 50k instances is within noise of the true median for a threshold
    # scale, and the stride is deterministic so the same mesh always gives the
    # same tolerance. Meshes below the cap are unsampled, so the small tests
    # are unaffected.
    if snap_tol > 0.0:
        _bf = all_orig_s[_bnd_mask]
        surface_vert_mask = np.zeros(len(positions), dtype=bool)
        surface_vert_mask[np.unique(_bf)] = True
        _ep = np.asarray([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
        _ev = current_tets[:, _ep].reshape(-1, 2)
        _stride = max(1, len(_ev) // 50000)
        _ev = _ev[::_stride]
        _med_edge = float(np.median(np.linalg.norm(
            positions[_ev[:, 1]] - positions[_ev[:, 0]], axis=1)))
        snap_dist = float(snap_tol) * _med_edge
        _log(f"[Cut] snap: {int(surface_vert_mask.sum())} surface vertices "
             f"held back; tol {snap_tol:.3f} x median edge {_med_edge:.5f} "
             f"= {snap_dist:.5f} world units from the plane")
    else:
        surface_vert_mask = None
        snap_dist = 0.0
    _log(f"[Cut] {len(surface_tet_set)} surface tets, "
          f"{len(current_tets) - len(surface_tet_set)} interior tets")

    # --- Symbolic perturbation of on-plane vertices (SoS-style) ---
    # For any vert with |signed_dist| < sos_eps, rewrite the CLASSIFICATION
    # signal to sit just below the plane. Positions are untouched. Because
    # the perturbation is per-vertex, every tet sharing a plane-hit vert
    # makes the same above/below decision in _split_crossed_tets, so no
    # phantom boundary faces get exposed and no extra seam-dup pass is needed.
    # The vert-side classification for FEM master picking is tracked
    # explicitly via the side_label array built below, so we do not need to
    # perturb positions.
    # Ref: Edelsbrunner-Mucke, Simulation of Simplicity, 1990.
    mesh_scale = float(np.linalg.norm(positions.max(axis=0) - positions.min(axis=0)))
    snap_eps   = mesh_scale * 1e-4
    # SoS only needs to break exact d==0 ties: signed_dist is computed once per
    # vert, so every tet sharing a vert reads the same sign already. Tolerance
    # only has to cover FP rounding noise from the (pos - origin) @ normal dot
    # product, which for float32 is ~1e-6 relative. 1e-5 gives a safe margin.
    # Kept strictly <= snap_eps so anything we relabel to below-side is also
    # physically snapped onto the plane by the rim-snap block (no jigsaw).
    sos_eps    = mesh_scale * 1e-5
    on_plane_mask = np.abs(signed_dist) < sos_eps
    if on_plane_mask.any():
        n_above_side = int(((signed_dist > 0) & on_plane_mask).sum())
        n_below_side = int(((signed_dist <= 0) & on_plane_mask).sum())
        signed_dist_split = signed_dist.copy()
        signed_dist_split[on_plane_mask] = -sos_eps
        _log(f"[Cut] SoS perturbation: {int(on_plane_mask.sum())} on-plane verts "
              f"labelled below ({n_above_side} above-side + {n_below_side} below-side, "
              f"threshold {sos_eps:.2e})")
    else:
        signed_dist_split = signed_dist

    # --- Phase 1a: per-crossing-tet split schedule ---
    # For each tet the blade will cut, compute split_travel_dist = the smallest
    # blade_travel value at which the blade cursor first reaches the tet
    # (min-projection of tet verts along blade_dir from origin). Progressive
    # splitting will use this to defer each tet's split until the blade
    # actually enters it. Phase 1a only logs stats -- no behavior change.
    if blade_dir is not None:
        _tet_dists  = signed_dist_split[current_tets]
        _cross_mask = ~(np.all(_tet_dists >= 0, axis=1)
                        | np.all(_tet_dists <= 0, axis=1))
        _cross_idx  = np.where(_cross_mask)[0]
        if len(_cross_idx) > 0:
            _tet_vert_pos    = positions[current_tets[_cross_idx]]
            _tet_travel_proj = (_tet_vert_pos - origin) @ blade_dir
            _split_schedule  = _tet_travel_proj.min(axis=1)
            _q = np.quantile(_split_schedule, [0.0, 0.25, 0.5, 0.75, 1.0])
            _log(f"[Sched] {len(_cross_idx)} crossing tets, "
                  f"split_travel_dist: min={_q[0]:.4f} q25={_q[1]:.4f} "
                  f"median={_q[2]:.4f} q75={_q[3]:.4f} max={_q[4]:.4f} "
                  f"span={_q[4]-_q[0]:.4f}")

    # --- Tet splitting ---
    (split_pos, above_tets, below_tets, inter_data,
     phantom_above_face_keys, unsplit_cross,
     above_parent, below_parent, unsplit_parent, snapped_verts) = \
        _split_crossed_tets(current_tets, positions, signed_dist_split,
                            surface_tet_indices=surface_tet_set,
                            split_mask=split_mask,
                            snap_dist=snap_dist,
                            surface_verts=surface_vert_mask)

    n_split = len(split_pos)
    n_inter = n_split - n_orig

    _log(f"[Cut] {len(above_tets):,} above-tets, {len(below_tets):,} below-tets, "
          f"{n_inter} intersection verts")

    # Abort only when the plane truly does not intersect the mesh. Testing
    # signed_dist_split covers the progressive-cut case where split_mask=False
    # leaves crossing tets in unsplit_cross and the above/below arrays only
    # hold non-crossing subsets (both can be empty for very small meshes).
    if not (signed_dist_split > 0).any() or not (signed_dist_split < 0).any():
        print("[Cut] Plane doesn't divide mesh -- aborting.")
        return None

    # --- Snap near-plane rim vertices to cut plane ---
    # Only snap original vertices that are nearly on the cut plane already
    # (floating-point tolerance fix).  Do NOT snap vertices that are genuinely
    # far from the plane: those are structural surface vertices whose positions
    # define the mesh shape, and moving them to the cut plane creates large
    # distorted triangles (visible as the spike/flap artifact on off-center cuts).
    # Intersection vertices from iv() already land exactly on the plane by
    # construction, so no snapping is needed for them.
    # mesh_scale and snap_eps already computed above.
    rim_set = set()
    for new_id, vi, vj, _ in inter_data:
        if vi < n_orig: rim_set.add(vi)
        if vj < n_orig: rim_set.add(vj)
    if rim_set:
        rim_arr  = np.array(sorted(rim_set), dtype=np.int32)
        snap_d   = signed_dist[rim_arr]
        close    = np.abs(snap_d) < snap_eps
        if close.any():
            split_pos[rim_arr[close]] -= snap_d[close, np.newaxis] * normal
            _log(f"[Cut] Snapped {int(close.sum())} near-plane rim vertices "
                  f"(threshold {snap_eps:.2e})")

    # --- THE MOVE: project snapped vertices onto the cut plane ---
    #
    # Reusing an endpoint instead of inserting a crossing is only half of the
    # algorithm. Steinemann et al. "moves this vertex onto the cutting
    # surface"; Nienhuys, section 3.2, "nodes are repositioned by projecting
    # them orthogonally onto the scalpel path". Reusing it in place leaves it
    # off the plane by its own distance, so the wound surface is not planar.
    #
    # That is not a cosmetic difference. Measured on the bunny before this
    # block existed: with snapping off the wound surface is flat to 0.5
    # degrees, and with snapping on 333 of 3253 wound faces tilted more than a
    # degree, 66 more than five, and the worst stood 84 degrees off the cut
    # plane. The tilt is the offset over the face's IN-PLANE extent, not over
    # a typical edge, so the vertices that hurt are the ones whose wound
    # neighbours are already close together: a small offset levers them into a
    # fin.
    #
    # NOTHING ON THE OUTSIDE MOVES. Every vertex here cleared the surface gate
    # in iv(), so it is interior to the original mesh by construction and no
    # boundary face names it. The assert states that rather than trusting it,
    # because the one way this block could dent the silhouette is if that gate
    # regressed, and the block above is the standing evidence that moving
    # structural surface vertices produces the spike artifact.
    #
    # THE DISPLACEMENT IS READ OFF split_pos, NOT OFF signed_dist, so that the
    # projection is idempotent. signed_dist was computed once from the input
    # positions, and the rim-snap block above has already moved some vertices
    # since. The two sets are not disjoint: a vertex can be the snap target of
    # one crossed edge while another crossed edge through it inserts a real
    # crossing, which puts it in rim_set. Subtracting the stale signed_dist
    # then moves such a vertex TWICE, landing it the same distance past the
    # plane on the other side. That is not hypothetical; it left a residual of
    # 1.2e-03 on the bunny, exactly the rim snap's own threshold, until this
    # was read from the current position instead.
    #
    # Reading the live offset also means the true geometric distance is used
    # rather than the SoS-perturbed classification signal, which would leave
    # the vertex a hair off the plane: the defect this block exists to remove.
    if snap_tol > 0.0 and snap_move and len(snapped_verts) > 0:
        _sv = np.asarray(snapped_verts, dtype=np.int64)
        assert surface_vert_mask is not None and \
            not bool(surface_vert_mask[_sv].any()), \
            "the snap's surface gate let a boundary vertex through; moving " \
            "it would change the model's outside"
        _d_now = (split_pos[_sv] - origin) @ normal
        _before = np.abs(_d_now)
        split_pos[_sv] -= _d_now[:, np.newaxis] * normal
        _after = np.abs((split_pos[_sv] - origin) @ normal)
        _log(f"[Cut] move: {len(_sv)} snapped interior vertices projected "
             f"onto the cut plane, by up to {_before.max():.5f} "
             f"(median {np.median(_before):.5f}); residual off-plane "
             f"{_after.max():.2e}")
    elif snap_tol > 0.0 and not snap_move and len(snapped_verts) > 0:
        _log(f"[Cut] move DISABLED: {len(snapped_verts)} snapped vertices "
             f"left off the plane, so the wound surface is not planar")

    # --- Extend per-vertex arrays ---
    split_vel   = np.zeros((n_split, 3), dtype=np.float32)
    split_mass  = np.zeros(n_split,      dtype=np.float32)
    split_fixed = np.zeros(n_split,      dtype=np.int32)
    split_vel[:n_orig]   = velocities
    split_mass[:n_orig]  = masses
    split_fixed[:n_orig] = fixed
    for new_id, vi, vj, t in inter_data:
        split_vel[new_id]   = velocities[vi] * (1-t) + velocities[vj] * t
        split_mass[new_id]  = masses[vi]     * (1-t) + masses[vj]     * t
        split_fixed[new_id] = 0

    # --- Vertex duplication (seam) ---
    # INTER verts (idx >= n_orig) appearing in both halves get a below-half
    # DUP. Because the SoS pass above ensures no ORIG has signed_dist == 0,
    # every ORIG is classified into exactly one half and never needs duping.
    _shared_all   = np.intersect1d(above_tets.ravel(), below_tets.ravel(),
                                   assume_unique=False)
    # The >= n_orig filter below rests on the SoS invariant quoted above: no
    # ORIG sits on the plane, so no ORIG is in both halves. SNAPPING BREAKS
    # THAT. A crossing snapped onto an original vertex puts that vertex into
    # the below half while its own uncrossed tets keep it in the above half,
    # and filtering it out here would leave it undoubled, welding the two
    # halves together at that point with nothing reporting it. So with
    # snapping on, every shared vertex is duplicated, ORIG included.
    if snap_tol > 0.0:
        shared_list = [int(v) for v in _shared_all]
        _n_orig_shared = sum(1 for v in shared_list if v < n_orig)
        if _n_orig_shared:
            _log(f"[Cut] {_n_orig_shared} ORIGINAL vertices are shared "
                 f"between the halves because a crossing snapped onto them, "
                 f"and are being duplicated with the seam")
    else:
        shared_list = [int(v) for v in _shared_all[_shared_all >= n_orig]]
    n_shared      = len(shared_list)
    _log(f"[Cut] Duplicating {n_shared} seam vertices")

    remap = np.arange(n_split, dtype=np.int32)
    for i, v in enumerate(shared_list):
        remap[v] = n_split + i

    shared_arr  = np.array(shared_list, dtype=np.int32)
    final_pos   = np.vstack([split_pos, split_pos[shared_arr]])
    final_vel   = np.vstack([split_vel, split_vel[shared_arr]])
    final_mass  = np.concatenate([split_mass,  split_mass[shared_arr]])
    final_fixed = np.concatenate([split_fixed, split_fixed[shared_arr]])

    new_below_tets = remap[below_tets]
    # Unsplit crossing tets keep their original ORIG indices -- they contain
    # only ORIGs (no INTERs or DUPs), so the seam remap does not apply.
    all_tets       = np.vstack([above_tets, new_below_tets, unsplit_cross])
    all_tets_parent = np.concatenate([above_parent, below_parent, unsplit_parent]).astype(np.int32)
    if len(unsplit_cross):
        _log(f"[Cut] {len(unsplit_cross)} unsplit crossing tets kept intact "
              f"(schedule not yet triggered)")

    # --- Per-vertex side label (SOFA/PhysBAM style) ---
    # Explicit +1 / -1 tag stamped at cut time so downstream code (FEM orphan
    # master picking, wound-face classification, etc.) does not have to
    # re-query sign((pos - origin) . normal) later. The SoS pass ensures
    # every ORIG has a nonzero signed_dist_split, so the sign is unambiguous
    # WHILE NO ORIG IS SHARED. Snapping breaks that, and the block below
    # relabels by half membership when snapping is on.
    #   [0, n_orig)         ORIG   -> +1 or -1 from signed_dist_split sign
    #   [n_orig, n_split)   INTER  -> +1 (stays with above half after remap)
    #   [n_split, end)      DUP    -> -1 (below-half copy by construction)
    side_label                     = np.empty(len(final_pos), dtype=np.int8)
    side_label[:n_orig]            = np.where(signed_dist_split >= 0, 1, -1).astype(np.int8)
    side_label[n_orig:n_split]     = 1
    side_label[n_split:]           = -1

    # SNAPPED ORIGINALS BELONG TO THE ABOVE HALF, whatever their sign says.
    #
    # The sign rule above is sound only while no ORIG is shared, which is the
    # SoS invariant. Snapping breaks it, and it breaks it precisely for the
    # vertices whose sign is least meaningful: a crossing is snapped because
    # its nearer endpoint sits within snap_dist of the plane, so that endpoint
    # is a hair from the plane by the test's own definition.
    #
    # The failure is not subtle. `remap` is applied to below_tets ONLY, so
    # after it every shared vertex appears in the above half and its
    # duplicate carries the below half -- which is exactly why INTER verts
    # are hard-labelled +1 two lines up. When a crossing snaps to the BELOW
    # endpoint, the above template takes that below
    # vertex directly, so the above half ends up holding a vertex labelled
    # -1. Orphan master picking reads this label, finds a below master for an
    # above vertex, and drives it across the plane: above verts stuck on the
    # below half.
    #
    # The mirror case has the same defect reversed: a crossing snapped to the
    # ABOVE endpoint collapses that vertex's above sub-tets, and if it had no
    # other above elements it ends up used only in the below half while still
    # labelled +1. Patching one direction would have left that one.
    #
    # So with snapping on, every ORIG is labelled by WHICH HALF ACTUALLY USES
    # IT after the remap, which is what the label means. The remap moves
    # shared vertices out of the below half, so the two sets are disjoint for
    # them; a vertex in neither (every one of its elements collapsed) keeps
    # its sign, since there is nothing better to say.
    if snap_tol > 0.0:
        _in_above = np.zeros(n_orig, dtype=bool)
        _in_below = np.zeros(n_orig, dtype=bool)
        _a = above_tets.ravel()
        _b = new_below_tets.ravel()
        _a = _a[_a < n_orig]
        _b = _b[_b < n_orig]
        _in_above[_a] = True
        _in_below[_b] = True
        _new = side_label[:n_orig].copy()
        _new[_in_above & ~_in_below] = 1
        _new[_in_below & ~_in_above] = -1
        _changed = int((_new != side_label[:n_orig]).sum())
        _both = int((_in_above & _in_below).sum())
        side_label[:n_orig] = _new
        if _changed or _both:
            _log(f"[Cut] side_label: {_changed} ORIG vertices relabelled from "
                 f"their sign to the half that actually uses them"
                 + (f"; {_both} are still in BOTH halves after the remap, "
                    f"which should not happen and means they were not "
                    f"duplicated" if _both else ""))

    # --- Rebuild simulator (skipped when caller is FEM and only wants topology) ---
    if build_simulator:
        new_sim = _SpringMassSimulator(
            vertices        = final_pos,
            tetrahedra      = all_tets,
            fixed_mask      = final_fixed,
            stiffness       = stiffness,
            gravity         = gravity,
            per_vertex_mass = final_mass,
        )
        new_sim.velocities.from_numpy(final_vel.astype(np.float32))

        # No spring zeroing: orig->new springs are structural tet edges that are
        # needed for mesh connectivity.  Zeroing them disconnects the disc from
        # the hemispheres (Fix 3 mistake — verified by force audit).
        # Collar deformation from opening velocity is physically correct elastic
        # behaviour; reduce opening_speed if it looks too violent.

        _log(f"[Cut] Simulator: {len(final_pos):,} verts, "
              f"{len(all_tets):,} tets, {len(new_sim._sa):,} springs")

        _print_spring_audit(new_sim._sa, new_sim._sb, new_sim._sr, new_sim._sk, n_orig)
    else:
        new_sim = None
        _log(f"[Cut] Topology only: {len(final_pos):,} verts, "
              f"{len(all_tets):,} tets (no spring-mass simulator built)")

    return (new_sim, final_pos, final_vel, final_mass, final_fixed,
            all_tets, n_orig, n_split, shared_list, remap, inter_data, orig_surf_set,
            phantom_above_face_keys, side_label, all_tets_parent)


def _filter_surface_faces(raw_surface, final_pos, normal, n_orig, n_split,
                           orig_surf_set, mesh_centroid=None,
                           inter_data=None, shared_list=None):
    """
    Partition raw boundary faces (from _extract_boundary_faces) into outer
    faces and wound faces.

    Winding is NOT re-applied here. _extract_boundary_faces already uses the
    robust opposite-vertex test which works for any mesh geometry, including
    non-convex meshes.  The old centroid and orig_surf_set approaches were
    sphere-only heuristics that dropped valid faces on complex meshes.

    Classification (index-only, no geometry needed):
      wound face: every vertex is "on the cut plane", meaning:
        - an intersection vertex (n_orig <= v < n_split), or
        - a dup seam vertex (v >= n_split).
      outer face: any face with at least one off-plane original vertex.

      SoS symbolic perturbation in _cut_topology_physics guarantees no ORIG
      has signed_dist == 0, so shared_list contains only INTER indices and
      seam-dup handling has a single uniform case.
    """
    seam_set = set(int(v) for v in shared_list) if shared_list else set()

    orig_surf_verts = set()
    if orig_surf_set:
        for face_key in orig_surf_set:
            orig_surf_verts.update(face_key)

    def on_plane(v):
        return v >= n_orig or v in seam_set

    outer = []
    wound = []
    n_phantom = 0

    for f in raw_surface:
        v0, v1, v2 = int(f[0]), int(f[1]), int(f[2])
        if on_plane(v0) and on_plane(v1) and on_plane(v2):
            wound.append(f)
        else:
            orig_vs = [v for v in (v0, v1, v2) if v < n_orig and v not in seam_set]
            new_vs  = [v for v in (v0, v1, v2) if on_plane(v)]
            if new_vs and orig_vs and orig_surf_verts:
                if any(v not in orig_surf_verts for v in orig_vs):
                    n_phantom += 1
                    continue   # discard phantom collar face (interior orig vert)
            outer.append(f)

    _log(f"[PhantomCollar] discarded {n_phantom} phantom collar faces")

    # [CollarFilter] Reconstruction-based phantom removal.
    # The virtual-node split algorithm inherently produces extra interior faces when
    # adjacent crossing tets land in different split cases and triangulate their shared
    # face differently. We detect them by reconstructing each collar face's pre-cut
    # parent and checking against orig_surf_set.
    # Collar flavours:
    #   above-side: face contains an inter vert in [n_orig, n_split).
    #   below-side: face contains a seam-dup vert in [n_split, n_split + len(shared_list))
    #               (the post-split remap rewrote shared inter verts to dup indices).
    # Map dup vert back to its original inter vert so reconstruction works for both halves.
    if inter_data is not None and orig_surf_set:
        ivert_above  = {int(nid): int(vi) for nid, vi, vj, t in inter_data}
        ivert_below  = {int(nid): int(vj) for nid, vi, vj, t in inter_data}
        dup_to_inter = ({n_split + i: int(shared_list[i]) for i in range(len(shared_list))}
                        if shared_list else {})
        filtered = []
        n_removed_a = 0
        n_removed_b = 0
        for f in outer:
            v0, v1, v2 = int(f[0]), int(f[1]), int(f[2])
            has_inter = any(n_orig <= v < n_split for v in (v0, v1, v2))
            has_dup   = any(v >= n_split          for v in (v0, v1, v2))
            if not (has_inter or has_dup):
                # Pure-orig face. It's genuine only if it was on the pristine
                # mesh boundary. Progressive-cut T-junctions (unsplit crossing
                # tet next to a split neighbor) expose an interior 4-vert face
                # that was previously shared between them -- drop those.
                if tuple(sorted((v0, v1, v2))) in orig_surf_set:
                    filtered.append(f)
                # else: T-junction phantom; drop silently.
                continue
            recon = set()
            for v in (v0, v1, v2):
                if v >= n_split:
                    inter = dup_to_inter.get(v, v)
                    recon.add(ivert_above.get(inter, inter))
                    recon.add(ivert_below.get(inter, inter))
                elif n_orig <= v < n_split:
                    recon.add(ivert_above.get(v, v))
                    recon.add(ivert_below.get(v, v))
                else:
                    recon.add(v)
            if len(recon) != 3 or tuple(sorted(recon)) in orig_surf_set:
                filtered.append(f)
            else:
                if has_dup:
                    n_removed_b += 1
                else:
                    n_removed_a += 1
        _log(f"[CollarFilter] removed {n_removed_a} above-collar + "
              f"{n_removed_b} below-collar = {n_removed_a + n_removed_b} extra faces; "
              f"{len(filtered)} outer faces remaining")
        outer = filtered

    outer_arr = (np.array(outer, dtype=np.uint32)
                 if outer else np.zeros((0, 3), dtype=np.uint32))
    return outer_arr, wound


def _select_surface_rows(precomp_cache: dict, split_mask: np.ndarray):
    """
    Rows of the precomputed face table that form the drawn surface.

    Returns (outer_rows, wound_rows), indices into the cache's per-face arrays.
    A row is live when its parent element is active for the current split state,
    and a live row is on the boundary when exactly one live row references its
    face key. The verdict column then says whether that boundary face is outer
    (0) or wound (1); anything else was dropped by the collar filters when the
    cache was built.

    This is the renderer's selection and the exported surface's selection, kept
    in one place because they must agree. Taking a boundary from the element
    array alone does not reproduce it: measured on a cut sphere, the full
    superset gives 862 non-manifold edges and 31 holes, and restricting to
    active elements still gives 736 non-manifold edges, where this selection is
    a closed manifold with every one of its 10,788 edges in exactly two faces.
    """
    face_parent             = precomp_cache['face_parent']
    face_parent_is_crossing = precomp_cache['face_parent_is_crossing']
    face_active_when_split  = precomp_cache['face_active_when_split']
    face_key_idx            = precomp_cache['face_key_idx']
    n_unique_keys           = precomp_cache['n_unique_keys']
    face_verdict            = precomp_cache['face_verdict']

    parent_split   = split_mask[face_parent]
    row_active_all = ((~face_parent_is_crossing)
                      | (parent_split == face_active_when_split))

    # bincount over int32 key indices is a single-pass C histogram; np.unique
    # with sort and inverse measured about 65 ms a frame on the bunny.
    key_count       = np.bincount(face_key_idx[row_active_all],
                                  minlength=n_unique_keys)
    boundary_row    = row_active_all & (key_count == 1)[face_key_idx]

    return (np.where(boundary_row & (face_verdict == 0))[0],
            np.where(boundary_row & (face_verdict == 1))[0])


def _orient_faces_outward(faces, fourth_verts, positions):
    """
    Flip any face whose normal points toward its parent element's fourth vertex.

    Both the outer and the wound surface need this and for the same reason: a
    face inherits the winding of the element it came from, and the wound's raw
    split winding points into the parent's interior, which renders dark and
    exports an inward normal. Orienting away from the fourth vertex is robust
    on non-convex meshes where a centroid test is not.
    """
    faces = np.asarray(faces)
    if len(faces) == 0:
        return faces
    faces = faces.copy()
    v0 = positions[faces[:, 0]]
    v1 = positions[faces[:, 1]]
    v2 = positions[faces[:, 2]]
    fp = positions[np.asarray(fourth_verts)]
    face_n    = np.cross(v1 - v0, v2 - v0)
    to_fourth = fp - (v0 + v1 + v2) / 3.0
    inward    = np.einsum('ij,ij->i', face_n, to_fourth) > 0
    if inward.any():
        faces[inward] = faces[inward][:, [0, 2, 1]]
    return faces


def _split_disc_verts_for_rendering(outer_faces, wound_faces, n_phys, n_orig):
    """
    Create rendering-only duplicate vertices for intersection vertices that appear
    in both disc (wound) faces and collar (outer) faces.

    Without duplication a single vertex index cannot simultaneously carry a
    sphere-surface normal (for collar shading) and a +-cut_normal (for disc
    shading).  This function remaps the disc face index buffer so those shared
    vertices use a fresh index backed by a duplicate position entry.

    Returns:
        remapped_wound  — (N, 3) uint32 array; disc-boundary vertices replaced
                          with new rendering-only indices >= n_phys. Callers
                          that expect a list can `list(remapped_wound)`.
        split_phys_idx  — 1D int32 array of physics vertex indices for the
                          duplicates (duplicate i lives at rendering index
                          n_phys + i). Empty array if no split needed.
    """
    wf_arr = (np.asarray(wound_faces, dtype=np.int64)
              if not isinstance(wound_faces, np.ndarray)
              else wound_faces.astype(np.int64, copy=False))
    of_arr = (np.asarray(outer_faces, dtype=np.int64)
              if not isinstance(outer_faces, np.ndarray)
              else outer_faces.astype(np.int64, copy=False))

    if wf_arr.size == 0:
        return (wf_arr.astype(np.uint32).reshape(-1, 3),
                np.array([], dtype=np.int32))

    # Disc verts: verts in an all->=n_orig wound face.
    all_ge = (wf_arr >= n_orig).all(axis=1)
    if not all_ge.any():
        return wf_arr.astype(np.uint32), np.array([], dtype=np.int32)
    disc_v = np.unique(wf_arr[all_ge].ravel())

    if of_arr.size == 0:
        return wf_arr.astype(np.uint32), np.array([], dtype=np.int32)
    collar_v = np.unique(of_arr.ravel())

    split_verts = np.intersect1d(disc_v, collar_v, assume_unique=True)
    if len(split_verts) == 0:
        return wf_arr.astype(np.uint32), np.array([], dtype=np.int32)

    # Table lookup: v -> remapped index (n_phys + i) or v unchanged.
    max_v = int(max(wf_arr.max(), split_verts.max())) + 1
    remap_lookup = np.arange(max_v, dtype=np.int64)
    remap_lookup[split_verts] = n_phys + np.arange(len(split_verts), dtype=np.int64)
    remapped = remap_lookup[wf_arr].astype(np.uint32)
    return remapped, split_verts.astype(np.int32)


def _split_old_wound_collar(outer_faces, old_wound_mask, next_dup_idx):
    """
    Vertex-split the collar of a PREVIOUS cut's wound (baked into the outer
    surface, so it arrives classified OUTER) for rendering.

    Verts shared between old-wound faces and body faces get a duplicate index
    used ONLY by the old-wound faces; body faces keep the originals. The
    per-vertex normal pass then accumulates each side separately, so the wound
    side and the body side get their own smooth normals -- eliminating the
    dark/bright spots that a single averaged normal produces at the rim, and
    yielding a sharp crease. This mirrors _split_disc_verts_for_rendering but for
    an all-ORIG old wound identified by a mask rather than by index range.

    outer_faces    : (N, 3) int array.
    old_wound_mask : (N,) bool, which outer faces are old-wound. May be None.
    next_dup_idx   : first free rendering-dup index (n_phys + any prior dups).
    Returns (remapped_outer_faces uint32, collar_phys_idx int32).
    """
    if old_wound_mask is None:
        return np.asarray(outer_faces, dtype=np.uint32), np.array([], dtype=np.int32)
    of = np.asarray(outer_faces, dtype=np.int64)
    owm = np.asarray(old_wound_mask, dtype=bool)
    if of.size == 0 or not owm.any() or owm.all():
        return of.astype(np.uint32), np.array([], dtype=np.int32)
    owf  = of[owm]
    body = of[~owm]
    ow_verts   = np.unique(owf)
    body_verts = np.unique(body)
    collar = np.intersect1d(ow_verts, body_verts)
    if len(collar) == 0:
        return of.astype(np.uint32), np.array([], dtype=np.int32)
    max_v = int(of.max()) + 1
    lut = np.arange(max_v, dtype=np.int64)
    lut[collar] = next_dup_idx + np.arange(len(collar), dtype=np.int64)
    out = of.copy()
    out[owm] = lut[owf]
    return out.astype(np.uint32), collar.astype(np.int32)


# ---------------------------------------------------------------------------
# Diagnostic helpers (Analysis 1 + 2)
# ---------------------------------------------------------------------------

def _print_spring_audit(sa: np.ndarray, sb: np.ndarray,
                        sr: np.ndarray, sk: np.ndarray,
                        n_orig: int):
    """
    Analysis 2 — rest-length distribution of orig->new springs after Fix 2.

    Prints how many such springs exist, their rest-length histogram, and how
    many were left active (not zeroed by Fix 2).  Run immediately after
    _cut_topology so the state reflects the fix that was applied.
    """
    orig_to_new = ((sa < n_orig) & (sb >= n_orig)) | ((sb < n_orig) & (sa >= n_orig))
    count = int(orig_to_new.sum())
    print(f"[SpringAudit] orig->new springs total: {count}")
    if count == 0:
        return

    rls      = sr[orig_to_new]
    active   = sk[orig_to_new] != 0.0
    n_active = int(active.sum())
    n_zeroed = count - n_active

    print(f"[SpringAudit] rest_len  min={rls.min():.4f}  mean={rls.mean():.4f}  "
          f"max={rls.max():.4f}  std={rls.std():.4f}")
    print(f"[SpringAudit] zeroed by Fix 2: {n_zeroed}   still active: {n_active}")

    bins   = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, float('inf')]
    labels = ['<0.01', '0.01-0.02', '0.02-0.05', '0.05-0.1',
              '0.1-0.2', '0.2-0.5', '>0.5']
    for lo, hi, label in zip(bins[:-1], bins[1:], labels):
        n_all = int(((rls >= lo) & (rls < hi)).sum())
        n_act = int(((rls[active] >= lo) & (rls[active] < hi)).sum()) if n_active > 0 else 0
        print(f"  {label:>12s}: {n_all:4d} total  {n_act:4d} active")


def _print_force_audit(forces: np.ndarray, n_orig: int, n_total: int):
    """
    Analysis 1 — net force magnitudes on the first simulated frame after a cut.

    Prints per-category statistics (original vertices vs new vertices) and the
    top-10 vertices by net force magnitude.  Called once after the first batch
    of substeps runs, so opening velocity has already been applied and spring
    forces from the compressed/stretched orig->new springs are visible.
    """
    mags = np.linalg.norm(forces, axis=1)
    orig_mags = mags[:n_orig]
    new_mags  = mags[n_orig:n_total] if n_total > n_orig else np.zeros(0)

    print(f"[ForceAudit] Net forces on frame 1 after cut:")
    top5_orig = np.sort(orig_mags)[::-1][:5]
    print(f"  Original verts ({n_orig}):  "
          f"max={orig_mags.max():.4f}  mean={orig_mags.mean():.5f}  "
          f"top5={top5_orig.round(4).tolist()}")
    if len(new_mags) > 0:
        top5_new = np.sort(new_mags)[::-1][:5]
        print(f"  New verts     ({len(new_mags)}):  "
              f"max={new_mags.max():.4f}  mean={new_mags.mean():.5f}  "
              f"top5={top5_new.round(4).tolist()}")

    top10_idx = np.argsort(mags)[::-1][:10]
    print(f"[ForceAudit] Top 10 vertices by |F|:")
    for rank, idx in enumerate(top10_idx):
        cat = "orig" if idx < n_orig else "new "
        print(f"  #{rank+1:2d}: vertex {idx:5d} ({cat})  |F|={mags[idx]:.5f}")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _extract_boundary_faces(tetrahedra: np.ndarray,
                             vertices:   np.ndarray = None) -> np.ndarray:
    """
    Return boundary triangles of a tetrahedral mesh (faces belonging to
    exactly one tetrahedron).  When vertices are supplied, winding is
    corrected so normals point outward.
    """
    face_combos      = np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]], dtype=np.int32)
    all_faces        = tetrahedra[:, face_combos].reshape(-1, 3)
    all_faces_sorted = np.sort(all_faces, axis=1)

    # Pack each (a, b, c) into one int64 (21 bits per slot) so unique runs on a
    # 1D array. axis=0 on 2D is ~10x slower (its argsort dominates the profile).
    assert int(all_faces_sorted.max()) < (1 << 21), "vertex index too large to pack"
    _keys = ((all_faces_sorted[:, 0].astype(np.int64) << 42)
           | (all_faces_sorted[:, 1].astype(np.int64) << 21)
           |  all_faces_sorted[:, 2].astype(np.int64))
    _, inverse, counts = np.unique(_keys, return_inverse=True, return_counts=True)

    boundary_mask  = (counts == 1)[inverse]
    boundary_faces = all_faces[boundary_mask].copy()

    if vertices is not None and len(boundary_faces) > 0:
        boundary_pos      = np.where(boundary_mask)[0]
        tet_indices       = boundary_pos // 4
        face_verts        = all_faces[boundary_pos]
        tet_verts         = tetrahedra[tet_indices]

        in_face = (tet_verts[:, :, np.newaxis] ==
                   face_verts[:, np.newaxis, :]).any(axis=2)
        fourth_vertex_idx = tet_verts[~in_face].reshape(-1)

        v0     = vertices[boundary_faces[:, 0]]
        v1     = vertices[boundary_faces[:, 1]]
        v2     = vertices[boundary_faces[:, 2]]
        fourth = vertices[fourth_vertex_idx]

        face_normals = np.cross(v1 - v0, v2 - v0)
        to_fourth    = fourth - (v0 + v1 + v2) / 3.0
        inward       = np.einsum('ij,ij->i', face_normals, to_fourth) > 0
        boundary_faces[inward] = boundary_faces[inward][:, [0, 2, 1]]

        # [WindingDiag] Re-check after correction: any face still pointing toward
        # its fourth vertex has genuinely wrong winding (not centroid-test noise).
        v0c     = vertices[boundary_faces[:, 0]]
        v1c     = vertices[boundary_faces[:, 1]]
        v2c     = vertices[boundary_faces[:, 2]]
        fn_post = np.cross(v1c - v0c, v2c - v0c)
        still_inward = np.einsum('ij,ij->i', fn_post, to_fourth) > 0
        n_still = int(still_inward.sum())
        if n_still:
            _log(f"[WindingDiag] {n_still} / {len(boundary_faces)} boundary faces still "
                  f"pointing toward their fourth vertex after winding correction")
        else:
            _log(f"[WindingDiag] 0 / {len(boundary_faces)} boundary faces have residual "
                  f"winding errors after correction")

    return boundary_faces.astype(np.uint32)


@ti.kernel
def _accumulate_normals_kernel(vertices: ti.types.ndarray(dtype=ti.f32, ndim=2),
                                indices:  ti.types.ndarray(dtype=ti.i32, ndim=2),
                                normals:  ti.types.ndarray(dtype=ti.f32, ndim=2)):
    for tri in range(indices.shape[0]):
        v0 = indices[tri, 0]
        v1 = indices[tri, 1]
        v2 = indices[tri, 2]
        p0 = ti.Vector([vertices[v0, 0], vertices[v0, 1], vertices[v0, 2]])
        p1 = ti.Vector([vertices[v1, 0], vertices[v1, 1], vertices[v1, 2]])
        p2 = ti.Vector([vertices[v2, 0], vertices[v2, 1], vertices[v2, 2]])
        n = (p1 - p0).cross(p2 - p0)
        for k in ti.static(range(3)):
            ti.atomic_add(normals[v0, k], n[k])
            ti.atomic_add(normals[v1, k], n[k])
            ti.atomic_add(normals[v2, k], n[k])


@ti.kernel
def _normalize_normals_kernel(normals: ti.types.ndarray(dtype=ti.f32, ndim=2)):
    for i in range(normals.shape[0]):
        n = ti.Vector([normals[i, 0], normals[i, 1], normals[i, 2]])
        length = n.norm()
        if length > 1e-6:
            n = n / length
        normals[i, 0] = n[0]
        normals[i, 1] = n[1]
        normals[i, 2] = n[2]


def _compute_normals(vertices: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute per-vertex normals on the GPU via Taichi."""
    normals = np.zeros_like(vertices, dtype=np.float32)
    _accumulate_normals_kernel(vertices, indices.astype(np.int32), normals)
    _normalize_normals_kernel(normals)
    return normals


def _compute_normals_post_cut(vertices:    np.ndarray,
                               indices:     np.ndarray,
                               n_orig:      int,
                               n_split:     int,
                               inter_data:  list,
                               shared_list: list,
                               cut_normal:  np.ndarray,
                               disc_eligible: np.ndarray = None) -> np.ndarray:
    """
    Normal computation for a cut mesh.  Fully vectorized -- no Python loops.

    disc_eligible: optional bool mask over render vertices. When given, a face
    is a disc face only if all three verts are eligible. Render duplicates of
    BAKED old-wound vertices (collar vertex-split, physical id < n_orig) are
    not; without this they satisfy `idx >= n_orig` and get snapped to the
    CURRENT cut's plane normal, shading an old-wound rim face inside-out.
    """
    normals = np.zeros_like(vertices, dtype=np.float32)
    idx_i32 = indices.astype(np.int32)
    _accumulate_normals_kernel(vertices, idx_i32, normals)
    _normalize_normals_kernel(normals)

    cut_n = (cut_normal / np.linalg.norm(cut_normal)).astype(np.float32)

    # Disc vertices: appear in any face where all three indices >= n_orig
    # (and, when known, are eligible: current-cut INTER/DUP or dups of them).
    if disc_eligible is not None and len(disc_eligible) >= idx_i32.max() + 1:
        disc_mask = np.all(disc_eligible[idx_i32], axis=1)
    else:
        disc_mask = np.all(idx_i32 >= n_orig, axis=1)
    if disc_mask.any():
        disc_arr = np.unique(idx_i32[disc_mask])
        # Near-plane intersection verts (t~0 or t~1) were reclassified from
        # wound to collar.  They appear in all-intersection-vert collar faces,
        # which triggers disc_mask=True.  Exclude them so they go through the
        # collar lerp path and get surface normals instead of +-cut_n.
        if inter_data:
            near_ids = np.array([d[0] for d in inter_data
                                 if d[3] < 0.01 or d[3] > 0.99], dtype=np.int32)
            if len(near_ids) > 0:
                disc_arr = disc_arr[~np.isin(disc_arr, near_ids)]
    else:
        disc_arr = np.empty(0, dtype=np.int32)

    # Lerp normals for collar-only intersection vertices (vectorized).
    if inter_data:
        inter_np  = np.array([(d[0], d[1], d[2], d[3]) for d in inter_data],
                              dtype=np.float64)
        new_ids   = inter_np[:, 0].astype(np.int32)
        vis       = inter_np[:, 1].astype(np.int32)
        vjs       = inter_np[:, 2].astype(np.int32)
        ts        = inter_np[:, 3].astype(np.float32)[:, np.newaxis]

        is_disc   = np.isin(new_ids, disc_arr)
        collar    = ~is_disc
        if collar.any():
            cids     = new_ids[collar]
            n_interp = normals[vis[collar]] * (1.0 - ts[collar]) + \
                       normals[vjs[collar]] * ts[collar]
            lengths  = np.linalg.norm(n_interp, axis=1, keepdims=True)
            valid    = (lengths.squeeze(axis=1) > 1e-6)
            n_interp[valid]  /= lengths[valid]
            n_interp[~valid]  = normals[vis[collar]][~valid]
            normals[cids]     = n_interp

    # Snap disc vertex normals to +-cut_n (vectorized).
    if len(disc_arr) > 0:
        dots = normals[disc_arr] @ cut_n          # (D,)
        nonzero = np.abs(dots) > 1e-6
        normals[disc_arr[nonzero]] = np.where(
            dots[nonzero, np.newaxis] < 0.0, -cut_n, cut_n)

    # Non-disc dup vertices: copy normal from seam partner (vectorized).
    if shared_list is not None and len(shared_list) > 0:
        seam_arr = np.asarray(shared_list, dtype=np.int32)
        dup_arr  = np.arange(n_split, n_split + len(seam_arr), dtype=np.int32)
        valid    = dup_arr < len(normals)
        if valid.any() and len(disc_arr) > 0:
            not_disc = ~np.isin(dup_arr[valid], disc_arr)
            tgt = dup_arr[valid][not_disc]
            src = seam_arr[valid][not_disc]
            normals[tgt] = normals[src]
        elif valid.any():
            normals[dup_arr[valid]] = normals[seam_arr[valid]]

    return normals


def _finalize_wound_slot_normals(exp_norm:            np.ndarray,
                                  exp_pos:             np.ndarray,
                                  all_render_faces:    np.ndarray,
                                  n_wound_faces:       int,
                                  n_outer_faces:       int,
                                  n_orig:              int,
                                  n_split:             int,
                                  n_phys:              int,
                                  disc_split_phys_idx: np.ndarray,
                                  cut_normal:          np.ndarray) -> np.ndarray:
    """
    Override normals for wound-face slots with the topologically-correct +-cut_n.

    The per-vertex normal pipeline (`_compute_normals_post_cut`) cannot give
    correct shading for a vertex that belongs to both a wound face and a
    collar face. This finalizer runs in the exploded (per-slot) frame and
    stamps `sign * cut_n` into every wound-face slot without touching
    collar/surface slots.

    Sign choice per wound face:
      1. Classify each vert by resolving RENDER_DUPs (>= n_phys) back to their
         physics index, then labelling INTER (n_orig <= v < n_split, i.e., the
         above-half's intersection copies) or DUP (>= n_split, i.e., the
         below-half's seam copies).
      2. All 3 verts INTER  -> "above-half" wound face.
         All 3 verts DUP    -> "below-half" wound face.
         Mixed              -> fall back to cross-product sign.
      3. The +-cut_n orientation of each half is not fixed a priori (cut_normal
         direction is caller-defined). We derive it by majority vote of the
         cross-product signs of same-class faces. This absorbs sliver-adjacent
         faces whose extracted winding is flipped -- the majority still gives
         the correct sign for the class, and the outlier gets overridden.

    exp_norm            : (F*3, 3) per-slot normal buffer (modified in place).
    exp_pos             : (F*3, 3) matching per-slot position buffer.
    all_render_faces    : (F, 3) face-vertex index array (outer + wound).
    n_wound_faces       : number of wound faces (sit after n_outer_faces).
    n_outer_faces       : number of outer faces at the start of the buffer.
    n_orig, n_split, n_phys : topology-split boundaries.
    disc_split_phys_idx : (K,) physics indices sourced by RENDER_DUPs at index
                          n_phys + i, or None if no disc-split duplication.
    cut_normal          : (3,) unit-ish cut-plane normal.
    """
    if n_wound_faces <= 0:
        return exp_norm
    cut_n = np.asarray(cut_normal, dtype=np.float32)
    cn_norm = float(np.linalg.norm(cut_n))
    if cn_norm < 1e-12:
        return exp_norm
    cut_n = cut_n / cn_norm

    start = n_outer_faces * 3
    stop  = start + n_wound_faces * 3
    if stop > len(exp_norm):
        return exp_norm

    # ---- Cross-product sign per face (used for majority vote + mixed fallback)
    p0 = exp_pos[start    : stop : 3]
    p1 = exp_pos[start + 1: stop : 3]
    p2 = exp_pos[start + 2: stop : 3]
    face_n = np.cross(p1 - p0, p2 - p0)
    dots   = face_n @ cut_n
    xsigns = np.where(dots >= 0.0, 1.0, -1.0).astype(np.float32)  # (Nw,)

    # ---- Topology-based per-vert classification with RENDER_DUP resolution
    wound_faces = np.asarray(all_render_faces[n_outer_faces:
                                              n_outer_faces + n_wound_faces],
                             dtype=np.int64)
    resolved = wound_faces.copy()
    if disc_split_phys_idx is not None and len(disc_split_phys_idx) > 0:
        rmask = resolved >= n_phys
        if rmask.any():
            resolved[rmask] = np.asarray(disc_split_phys_idx,
                                          dtype=np.int64)[resolved[rmask] - n_phys]
    is_inter = (resolved >= n_orig) & (resolved < n_split)
    is_dup   = resolved >= n_split
    all_inter = is_inter.all(axis=1)
    all_dup   = is_dup.all(axis=1)

    # ---- Majority cross-sign per class defines the class -> +-cut_n mapping
    def _majority_sign(mask, default):
        if not mask.any():
            return float(default)
        s = float(xsigns[mask].sum())
        return 1.0 if s > 0 else (-1.0 if s < 0 else float(default))
    inter_sign = _majority_sign(all_inter, +1.0)
    dup_sign   = _majority_sign(all_dup,   -1.0)

    # ---- Final sign per face
    final_signs = xsigns.copy()
    final_signs[all_inter] = inter_sign
    final_signs[all_dup]   = dup_sign
    # mixed faces keep their cross-product sign

    signed = final_signs[:, np.newaxis] * cut_n[np.newaxis, :]
    exp_norm[start:stop] = np.repeat(signed, 3, axis=0)
    return exp_norm


def _update_vbo(vao: int, vbo: int, data: np.ndarray):
    """Upload new data into an existing VBO (no reallocation)."""
    flat = data.flatten().astype(np.float32)
    gl.glBindVertexArray(vao)
    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo)
    gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, flat.nbytes, flat)
    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
    gl.glBindVertexArray(0)


# Face-category palette, as (outer, collar, wound). The debug default is
# chosen for separation on screen while a cut is being inspected, which is why
# it is saturated and why no two categories are near each other in hue.
#
# It is a module constant rather than three literals inside the classifier so
# that a caller can replace it. Figure mode does exactly that: a document
# figure wants the same restrained blue-and-orange as the rest of the figures,
# not a debug view's green and red, and the CATEGORIES are what carries the
# information either way.
DEBUG_PALETTE = {
    'outer':  [0.3, 0.5, 0.8],
    'collar': [0.3, 0.7, 0.4],
    'wound':  [0.85, 0.1, 0.1],
}


def set_face_palette(outer=None, collar=None, wound=None):
    """Replace one or more category colours. Each is an RGB triple in 0..1."""
    for key, value in (('outer', outer), ('collar', collar), ('wound', wound)):
        if value is not None:
            DEBUG_PALETTE[key] = [float(c) for c in value]


def _compute_debug_face_colors(faces: np.ndarray, n_orig: int,
                               shared_list=None) -> np.ndarray:
    """
    Assign one color per face (not per vertex) for crisp unblended debug rendering.
    Categories, coloured from DEBUG_PALETTE:
      outer  — regular outer face  (no vertex on the cut plane)
      collar — collar face         (some but not all vertices on the plane)
      wound  — disc / wound face   (every vertex on the plane)

    PASS shared_list WHENEVER YOU HAVE IT. A vertex is on the cut plane if its
    index is >= n_orig OR it is an original vertex that snapping pulled onto
    the plane, and shared_list is where the snapped ones are recorded. Judging
    by index alone sorts any wound face holding a snapped vertex into collar,
    which painted 4 to 8 per cent of the cut surface green: one snapped vertex
    mis-colours every face around it, so 52 of them mis-coloured 583 faces on
    a measured run.

    Omitting it falls back to the index test, which is correct only when
    nothing was snapped. That is why it is a parameter with a default rather
    than being required: callers that genuinely have no seam list still work,
    and the ones that do have it now pass it.

    Returns (N_faces, 3) float32.
    """
    n = len(faces)
    colors = np.tile(DEBUG_PALETTE['outer'], (n, 1)).astype(np.float32)
    if n == 0:
        return colors

    on_plane = np.zeros(max(int(faces.max()) + 1, n_orig), dtype=bool)
    on_plane[n_orig:] = True
    if shared_list is not None and len(shared_list) > 0:
        seam = np.asarray(shared_list, dtype=np.int64)
        on_plane[seam[(seam >= 0) & (seam < len(on_plane))]] = True

    v_on = on_plane[faces]
    all_on = v_on.all(axis=1)
    any_on = v_on.any(axis=1)

    colors[any_on & ~all_on] = DEBUG_PALETTE['collar']
    colors[all_on]           = DEBUG_PALETTE['wound']

    n_green = int((any_on & ~all_on).sum())
    n_red   = int(all_on.sum())
    _log(f"[Cut] Debug colors: {n_green} collar faces (green), {n_red} disc faces (red), "
          f"{n - n_green - n_red} outer faces (blue)")
    return colors


# ---------------------------------------------------------------------------
# Face category color cycling  (V key, requires --debug-colors shader)
# ---------------------------------------------------------------------------

_CAT_COLORS = np.array([
    [1.0, 1.0, 1.0],    # 0 white  — pure surface (all original verts)
    [1.0, 0.55, 0.0],   # 1 orange — valid collar (mixed orig+inter, outward-facing)
    [1.0, 1.0, 0.0],    # 2 yellow — all-intersection outer (reclassified near-plane)
    [1.0, 0.0, 0.5],    # 3 pink   — Cat3 reconstruction phantom (over-filters 1+3 collar)
    [0.0, 1.0, 0.5],    # 4 cyan   — tet-provenance phantom (parent crossing tet is interior)
], dtype=np.float32)

_CAT_NAMES = [
    "pure-surface outer (white)  — all-original verts",
    "valid collar outer (orange) — reconstructed original face is in orig_surf_set",
    "all-inter outer    (yellow) — all intersection verts",
    "phantom collar     (pink)   — reconstructed original face not in orig_surf_set (over-filters)",
    "tet-provenance phantom (cyan) — parent crossing tet has no face in orig_surf_set",
]


def _compute_face_categories(all_render_faces: np.ndarray, n_outer: int,
                              n_orig: int, n_split: int,
                              inter_data=None, orig_surf_set=None,
                              phantom_keys=None) -> np.ndarray:
    """
    Classify each outer face into one of 4 categories.
    Wound faces (beyond n_outer) are left as 0 -- they are hidden.

    Cat 3 (phantom): a collar face whose reconstructed original tet face is not
    in orig_surf_set.  Reconstruction: union of (face orig verts) + (both
    endpoints of every intersection edge in the face), keeping only orig verts
    (< n_orig).  If the result is not exactly 3 orig verts or those 3 are not
    in orig_surf_set, the face came from an interior tet face, not a surface
    one -- it is a phantom exposed by a non-conforming split.
    """
    cats = np.zeros(len(all_render_faces), dtype=np.int32)
    arr  = all_render_faces.astype(np.int64)    # (N, 3)
    vmax = arr.max(axis=1)
    vmin = arr.min(axis=1)

    outer_mask = np.zeros(len(all_render_faces), dtype=bool)
    outer_mask[:n_outer] = True

    cats[outer_mask & (vmax < n_orig)] = 0
    cats[outer_mask & (vmax >= n_orig) & (vmin < n_orig)] = 1
    cats[outer_mask & (vmin >= n_orig)] = 2

    # Cat 3: phantom collar -- cat 1 face whose reconstructed original tet face
    # is not in orig_surf_set.
    if inter_data is not None and orig_surf_set is not None:
        inter_edge = {int(d[0]): (int(d[1]), int(d[2])) for d in inter_data}
        cat1_idx   = np.where(cats == 1)[0]
        for idx in cat1_idx:
            f        = all_render_faces[idx]
            all_orig = set()
            for v in f:
                v = int(v)
                if v < n_orig:
                    all_orig.add(v)
                elif v < n_split:
                    va, vb = inter_edge.get(v, (None, None))
                    if va is not None:
                        all_orig.add(va)
                        all_orig.add(vb)
            # Only keep original verts (below verts from inter edges are orig too)
            all_orig = {v for v in all_orig if v < n_orig}
            if len(all_orig) != 3 or tuple(sorted(all_orig)) not in orig_surf_set:
                cats[idx] = 3

    # Cat 4: tet-provenance phantom — parent crossing tet is an interior tet.
    if phantom_keys is not None:
        for idx in range(n_outer):
            f   = all_render_faces[idx]
            key = tuple(sorted([int(f[0]), int(f[1]), int(f[2])]))
            if key in phantom_keys:
                cats[idx] = 4

    return cats


def _build_springs(vertices: np.ndarray, tetrahedra: np.ndarray) -> tuple:
    """Extract unique edges and compute rest lengths."""
    edge_pairs = np.array([[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]])
    all_edges  = tetrahedra[:, edge_pairs].reshape(-1, 2)
    all_edges  = np.sort(all_edges, axis=1)

    # Pack each (lo, hi) pair into a single int64 so np.unique runs on a 1D
    # array. axis=0 on 2D is a known slow path; the packed form is 5-10x faster.
    lo = all_edges[:, 0].astype(np.int64)
    hi = all_edges[:, 1].astype(np.int64)
    keys = (lo << 32) | hi
    unique_keys = np.unique(keys)
    sa = (unique_keys >> 32).astype(np.int32)
    sb = (unique_keys & 0xFFFFFFFF).astype(np.int32)

    rest = np.linalg.norm(
        vertices[sb] - vertices[sa], axis=1
    ).astype(np.float32)
    return sa, sb, rest
