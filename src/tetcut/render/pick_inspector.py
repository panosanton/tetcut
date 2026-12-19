"""
Ctrl+click debug picker for the Taichi simulation.

Ray-casts from the cursor into the scene, finds the closest rendered
triangle, then dumps everything we know about that face, the tets that
share those 3 verts, and each vertex's live state (position, velocity,
mass, fixed/orphan flags, cutting springs). Also highlights the picked
face and the rest of its parent tet(s) in the mesh's per-face color
buffer if --debug-colors is enabled.

Usage:
  Ctrl + Left click : pick nearest triangle, print + highlight
  Ctrl + Right click: clear highlight

The picker reads live positions from comp.method.get_positions() and
walks numpy arrays; it never touches Taichi kernels.
"""

import math

import numpy as np
import glm
import OpenGL.GL as gl


# ---------------------------------------------------------------------------
# Ray-triangle math
# ---------------------------------------------------------------------------

def _build_ray(view, projection, cam_pos, cursor_x, cursor_y, win_w, win_h):
    """Build a world-space ray from a cursor pixel.

    view, projection : glm.mat4
    cam_pos          : np.ndarray shape (3,)
    cursor_x, cursor_y : float, pixel coords (GLFW convention: (0,0) top-left)
    win_w, win_h     : int

    Returns (origin, direction) as np.ndarray shape (3,), direction normalised.
    """
    ndc_x = (2.0 * cursor_x / win_w) - 1.0
    ndc_y = 1.0 - (2.0 * cursor_y / win_h)   # GL flips Y

    inv_proj = glm.inverse(projection)
    inv_view = glm.inverse(view)

    # ray in view space: pick a point on the near plane (z = -1 in NDC)
    clip_p = glm.vec4(ndc_x, ndc_y, -1.0, 1.0)
    eye_p  = inv_proj * clip_p
    eye_dir = glm.vec4(eye_p.x, eye_p.y, -1.0, 0.0)  # forward in view space

    world_dir = inv_view * eye_dir
    dir_np = np.array([world_dir.x, world_dir.y, world_dir.z], dtype=np.float32)
    dir_np /= np.linalg.norm(dir_np)

    return cam_pos.astype(np.float32), dir_np


def _ray_intersect_all(origin, direction, positions, faces):
    """Vectorised Moller-Trumbore across all triangles.

    origin    : (3,) float32
    direction : (3,) float32
    positions : (N, 3) float32
    faces     : (F, 3) int (uint32/int32/int64)

    Returns (best_face_idx, best_t) or (None, +inf).
    """
    if len(faces) == 0:
        return None, float('inf')

    v0 = positions[faces[:, 0]]
    v1 = positions[faces[:, 1]]
    v2 = positions[faces[:, 2]]

    e1 = v1 - v0
    e2 = v2 - v0
    h  = np.cross(direction, e2)
    a  = np.einsum('ij,ij->i', e1, h)

    valid = np.abs(a) > 1e-8
    f     = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
    s     = origin - v0
    u     = f * np.einsum('ij,ij->i', s, h)
    q     = np.cross(s, e1)
    v     = f * np.einsum('j,ij->i', direction, q)
    t     = f * np.einsum('ij,ij->i', e2, q)

    hit = valid & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 1e-4)
    if not hit.any():
        return None, float('inf')

    t_masked = np.where(hit, t, np.inf)
    best     = int(np.argmin(t_masked))
    return best, float(t_masked[best])


# ---------------------------------------------------------------------------
# Topology helpers
# ---------------------------------------------------------------------------

def _classify_vert(v, n_orig, n_split, n_phys):
    if n_orig is not None and v < n_orig:
        return "ORIG"
    if n_split is not None and v < n_split:
        return "INTER"
    if n_phys is None or v < n_phys:
        return "DUP"
    return "RENDER_DUP"


def _find_tets_containing(face_verts, tets):
    """Return tet indices whose 4 verts include all 3 face verts (unordered)."""
    fv = set(int(v) for v in face_verts)
    if len(fv) != 3:
        return []
    hits = []
    for i, t in enumerate(tets):
        tv = set(int(v) for v in t)
        if fv.issubset(tv):
            hits.append(int(i))
    return hits


def _find_tets_containing_vectorised(face_verts, tets_np):
    """Fast path when tets is a (T, 4) numpy array."""
    fv0, fv1, fv2 = int(face_verts[0]), int(face_verts[1]), int(face_verts[2])
    has0 = (tets_np == fv0).any(axis=1)
    has1 = (tets_np == fv1).any(axis=1)
    has2 = (tets_np == fv2).any(axis=1)
    idx  = np.where(has0 & has1 & has2)[0]
    return [int(i) for i in idx]


def _tet_volume(vert_positions_4x3):
    p = vert_positions_4x3
    return float(abs(np.linalg.det(np.stack(
        [p[1] - p[0], p[2] - p[0], p[3] - p[0]]))) / 6.0)


# ---------------------------------------------------------------------------
# Main pick + dump
# ---------------------------------------------------------------------------

def pick_and_dump(comp, mesh_comp, camera_comp, camera_transform,
                  cursor_x, cursor_y, win_w, win_h):
    """Run the whole pipeline. Prints to stdout. Returns hit face info or None."""
    if comp.method is None or comp.simulator is None:
        print("[Pick] no simulator yet")
        return None

    # ---- Camera ray ---------------------------------------------------------
    cam_pos = np.array([camera_transform.translation.x,
                        camera_transform.translation.y,
                        camera_transform.translation.z], dtype=np.float32)
    origin, direction = _build_ray(
        camera_comp.view, camera_comp.projection,
        cam_pos, cursor_x, cursor_y, win_w, win_h)

    # ---- Rendered vertex positions (live) -----------------------------------
    pos_active = comp.method.get_positions()  # (n_active, 3)
    if (comp._disc_split_phys_idx is not None
            and len(comp._disc_split_phys_idx) > 0):
        render_pos = np.vstack([pos_active,
                                 pos_active[comp._disc_split_phys_idx]])
    else:
        render_pos = pos_active

    # ---- Currently-rendered faces (respect wound reveal + T-key state) -----
    faces_to_test = _current_rendered_faces(comp)
    if faces_to_test is None or len(faces_to_test) == 0:
        print("[Pick] no rendered faces")
        return None

    # ---- Ray-triangle -------------------------------------------------------
    face_row, t_hit = _ray_intersect_all(origin, direction, render_pos,
                                          faces_to_test)
    if face_row is None:
        print("[Pick] ray missed all rendered faces")
        return None
    face_verts = faces_to_test[face_row]
    hit_point  = origin + direction * t_hit
    face_bucket, face_bucket_idx = _classify_face_bucket(comp, face_row)

    # ---- Face info ----------------------------------------------------------
    n_orig  = comp._n_orig
    n_split = comp._n_split
    n_phys  = pos_active.shape[0]
    v_cls = [_classify_vert(int(v), n_orig, n_split, n_phys) for v in face_verts]
    print(f"\n[Pick] ------------------------------------------------------")
    print(f"[Pick] cursor=({cursor_x:.0f}, {cursor_y:.0f})  "
          f"hit at t={t_hit:.4f}  world=({hit_point[0]:+.4f}, "
          f"{hit_point[1]:+.4f}, {hit_point[2]:+.4f})")
    print(f"[Pick] Face: bucket={face_bucket} local_idx={face_bucket_idx} "
          f"verts={[int(v) for v in face_verts]} classes={v_cls}")

    # dist_to_plane per vertex (if cut is active)
    if comp._cut_normal is not None:
        cut_origin = np.array(comp.cut_plane_origin, dtype=np.float32)
        cut_normal = np.array(comp._cut_normal,        dtype=np.float32)
        for v, cls in zip(face_verts, v_cls):
            p = render_pos[int(v)]
            d = float(np.dot(p - cut_origin, cut_normal))
            print(f"[Pick]   vert {int(v):>6d} [{cls:5}]  "
                  f"pos=({p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f})  "
                  f"dist_to_plane={d:+.4f}")

    # Per-face-vertex normals (from the VBO — what the shader actually samples).
    _dump_picked_face_normals(comp, mesh_comp, face_row, face_verts)

    # ---- Parent tets --------------------------------------------------------
    # RENDER_DUPs (>= n_phys) must be resolved back to their physics index
    # BEFORE searching the tet array, which only ever holds physics indices.
    # Without this, every face carrying a disc-rim or old-wound duplicate
    # reports "Parent tets (0): []" by construction. And because the "all
    # parents inert" warning below is guarded on having found at least one
    # parent, the inspector was structurally silent on exactly the faces it
    # was written to diagnose: the wound faces at the disc rim, which are the
    # ones that cave in. A face the instrument cannot see is indistinguishable
    # from a face with no parent at all.
    tets_np = comp.simulator._tets.to_numpy()[:comp.simulator.n_tets]
    raw_fv = [int(v) for v in face_verts]
    search_verts = np.asarray(raw_fv, dtype=np.int64)
    dsi = comp._disc_split_phys_idx
    if dsi is not None and len(dsi) > 0 and n_phys is not None:
        rmask = search_verts >= n_phys
        if rmask.any():
            _dsi = np.asarray(dsi, dtype=np.int64)
            _off = search_verts[rmask] - n_phys
            _ok = _off < len(_dsi)
            if not _ok.all():
                print(f"[Pick] WARNING: {int((~_ok).sum())} RENDER_DUP index "
                      f"past the end of _disc_split_phys_idx "
                      f"({len(_dsi)} entries), so it is not resolvable")
            _res = search_verts[rmask].copy()
            _res[_ok] = _dsi[_off[_ok]]
            search_verts[rmask] = _res
    resolved_fv = [int(v) for v in search_verts]
    if resolved_fv != raw_fv:
        print(f"[Pick] Parent search on resolved verts {resolved_fv} "
              f"(RENDER_DUP -> physics source)")
    n_distinct = len(set(resolved_fv))
    if n_distinct < 3:
        print(f"[Pick] WARNING: the resolved triple has only {n_distinct} "
              f"distinct physics verts, so it does not name one face; the "
              f"parent list below is every tet holding all of them")
    parent_tets = _find_tets_containing_vectorised(search_verts, tets_np)
    print(f"[Pick] Parent tets ({len(parent_tets)}): {parent_tets}")

    # FEM activation + sliver bookkeeping for each parent slot.
    method  = comp.method
    W_np      = comp.simulator._W.to_numpy()[:comp.simulator.n_tets]
    Wrest_np  = comp.simulator._W_rest.to_numpy()[:comp.simulator.n_tets]
    sliver_set = set()
    _ss = getattr(method, '_sliver_slots', None)
    if _ss is not None and len(_ss) > 0:
        sliver_set = set(int(s) for s in _ss)
    full_parent   = getattr(method, '_full_all_tets_parent', None)
    crossing_mask = getattr(method, '_crossing_mask', None)
    n_full_tets   = (len(method._full_all_tets)
                     if getattr(method, '_full_all_tets', None) is not None else None)
    crossing_idx  = (np.where(crossing_mask)[0]
                     if crossing_mask is not None else None)

    for ti in parent_tets:
        tv = tets_np[ti]
        tp = pos_active[tv]
        vol = _tet_volume(tp)
        tv_cls = [_classify_vert(int(v), n_orig, n_split, n_phys) for v in tv]
        w  = float(W_np[ti])
        wr = float(Wrest_np[ti])
        if w > 0.0:
            state = "ACTIVE"
        elif wr > 0.0:
            state = "INERT(activatable)"
        else:
            state = "INERT(permanent)"
        flag_str = " [SLIVER]" if ti in sliver_set else ""
        parent_str = ""
        if n_full_tets is not None:
            if ti < n_full_tets and full_parent is not None:
                parent_str = (f" parent_pristine={int(full_parent[ti])}"
                              f"(split-block)")
            elif crossing_idx is not None and ti - n_full_tets < len(crossing_idx):
                parent_str = (f" parent_pristine={int(crossing_idx[ti - n_full_tets])}"
                              f"(unsplit-block)")
        print(f"[Pick]   tet #{ti}: verts={tv.tolist()} classes={tv_cls} "
              f"vol={vol:.6e} W={w:.3e} W_rest={wr:.3e} {state}{flag_str}{parent_str}")

    # A drawn face whose every parent tet is inert has no elastic stiffness of
    # its own: nothing resists shearing it, and its shape is only whatever its
    # three vertices' OTHER live tets happen to leave it. Worth calling out,
    # because the eye reads such a face as part of the surface while the solver
    # does not know it exists.
    _pw = [float(W_np[t]) for t in parent_tets]
    if len(_pw) > 0 and max(_pw) <= 0.0:
        print(f"[Pick]   >> ALL {len(_pw)} parent tet(s) INERT: this drawn face "
              f"carries NO elastic stiffness; its shape follows its verts' "
              f"other live tets only")
    elif len(_pw) > 0:
        _nlive = sum(1 for w in _pw if w > 0.0)
        print(f"[Pick]   >> {_nlive} of {len(_pw)} parent tet(s) LIVE: this "
              f"face's shape IS controlled by an element, so a displacement "
              f"here is that element's equilibrium, not an unbacked face")
    else:
        # Now that RENDER_DUPs are resolved, an empty list is a real result
        # rather than an artefact of searching physics indices for a render
        # index. It means no tetrahedron, live or inert, has these three
        # vertices as a face: the face is drawn from a triple that was never
        # an element face, which is the phantom class the CollarFilter exists
        # to catch.
        print(f"[Pick]   >> NO parent tet at all, live or inert, holds these "
              f"three verts. The face is drawn from a triple that is not an "
              f"element face (phantom), OR the surface arrays are keyed to a "
              f"topology the simulator no longer holds")

    # ---- Bake history (why is this face in/out of the carried set?) --------
    _dump_bake_history(method, face_verts, n_orig)

    # ---- Old-wound flat-shade flag (why is this face still smooth?) ---------
    # Direct readout: is THIS face flagged as previous-cut wound (so the render
    # would flat-shade it under --flat-old-wound)? Checks both the carried set
    # (baked-index triples) and the render cache's face_is_old_wound mask.
    try:
        _tri = tuple(sorted(int(v) for v in face_verts))
        _cws = getattr(method, '_carried_wound_set', None)
        _in_carried = (_cws is not None) and (_tri in _cws)
        _flag_on = bool(getattr(method, '_flat_old_wound', False))
        _cache = getattr(method, '_precomp_render_cache', None)
        _in_cache_mask = None
        if _cache is not None and _cache.get('face_is_old_wound') is not None:
            _fv_cache = _cache['face_verts']
            _fkeys = np.sort(_fv_cache, axis=1)
            _hit = np.where((_fkeys[:, 0] == _tri[0]) & (_fkeys[:, 1] == _tri[1])
                            & (_fkeys[:, 2] == _tri[2]))[0]
            if len(_hit) > 0:
                _in_cache_mask = bool(_cache['face_is_old_wound'][_hit].any())
            else:
                _in_cache_mask = "face-not-in-cache-table"
        print(f"[OldWound] flat_old_wound_flag={_flag_on}  "
              f"in_carried_wound_set={_in_carried}  "
              f"face_is_old_wound(cache)={_in_cache_mask}  "
              f"carried_set_size={0 if _cws is None else len(_cws):,}")
    except Exception as _e:
        print(f"[OldWound] check skipped ({_e})")

    # ---- Per-vertex live state ---------------------------------------------
    # resolved_fv is in here so a RENDER_DUP's physics source gets a state
    # line too. Without it the dup prints "outside active range" and the
    # vertex whose motion it actually follows never appears at all.
    _dump_vertex_states(comp, list(set(raw_fv) | set(resolved_fv)
                                    | {int(v) for ti in parent_tets
                                       for v in tets_np[ti]}),
                        n_orig=n_orig, n_split=n_split)

    # ---- Highlight if debug-colors are enabled ------------------------------
    _apply_highlight(comp, mesh_comp, face_row, face_verts, parent_tets, tets_np)

    return {
        'face_row':  face_row,
        'face_verts': [int(v) for v in face_verts],
        'parent_tets': parent_tets,
        'hit_point': hit_point.tolist(),
    }


# ---------------------------------------------------------------------------
# Sub-helpers
# ---------------------------------------------------------------------------

def _current_rendered_faces(comp):
    """Faces currently visible: outer + revealed wound (respecting hide_wound_faces
    and _wound_face_ptr). Returned as a (F, 3) int32 array. Falls back to the
    pre-cut surface when no cut has happened yet."""
    if comp._outer_faces is None:
        if getattr(comp, 'surface_indices', None) is not None:
            return np.asarray(comp.surface_indices, dtype=np.int64)
        return None
    outer = np.asarray(comp._outer_faces, dtype=np.int64)
    if getattr(comp, 'hide_wound_faces', False):
        return outer
    n_revealed = int(getattr(comp, '_wound_face_ptr', 0))
    if n_revealed <= 0 or getattr(comp, '_all_render_faces', None) is None:
        return outer
    # _all_render_faces holds outer followed by wound (in reveal order).
    all_faces = np.asarray(comp._all_render_faces, dtype=np.int64)
    return all_faces[: len(outer) + n_revealed]


def _classify_face_bucket(comp, face_row):
    """Return ('OUTER', local_idx) or ('WOUND', local_idx) based on face_row."""
    n_outer = int(getattr(comp, '_n_outer_faces', 0))
    if n_outer == 0 and comp._outer_faces is not None:
        n_outer = len(comp._outer_faces)
    if face_row < n_outer:
        return "OUTER", int(face_row)
    return "WOUND", int(face_row - n_outer)


def _dump_picked_face_normals(comp, mesh_comp, face_row, face_verts):
    """Print the 3 face-vertex normals the shader will sample for this face.

    Exploded (unindexed) layout: slots [face_row*3, face_row*3+1, face_row*3+2].
    Indexed layout: slots [face_verts[0], face_verts[1], face_verts[2]].
    Reads directly from the normal VBO (mesh_comp.buffers[1]) so we see the same
    data the shader sees.
    """
    if len(mesh_comp.buffers) < 2:
        print(f"[Pick] no normal VBO (buffers={len(mesh_comp.buffers)})")
        return
    exploded = bool(getattr(comp, '_face_expanded', False))
    if exploded:
        slots = [face_row * 3 + i for i in range(3)]
    else:
        slots = [int(v) for v in face_verts]

    try:
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, mesh_comp.buffers[1])
        normals = np.empty((3, 3), dtype=np.float32)
        stride = 3 * 4  # 3 float32
        for k, s in enumerate(slots):
            data = gl.glGetBufferSubData(gl.GL_ARRAY_BUFFER, s * stride, stride)
            normals[k] = np.frombuffer(data, dtype=np.float32).copy()
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
    except Exception as e:
        print(f"[Pick] normal VBO read failed: {e}")
        return

    label = "exploded" if exploded else "indexed"
    # A flat-shaded face carries the same normal in all three slots, which is
    # the expected case and does not need three identical lines. Only the
    # disagreement is worth the room.
    _same = (len(normals) == 3
             and float(np.abs(normals - normals[0]).max()) <= 1e-6)
    if _same:
        n = normals[0]
        print(f"[Pick] Face-vertex normals ({label} VBO, buffer[1]): all 3 "
              f"slots ({slots[0]}..{slots[-1]}) identical, "
              f"n=({n[0]:+.4f}, {n[1]:+.4f}, {n[2]:+.4f})  "
              f"|n|={float(np.linalg.norm(n)):.4f}")
        return
    print(f"[Pick] Face-vertex normals ({label} VBO, buffer[1]):")
    for k, (s, v) in enumerate(zip(slots, face_verts)):
        n = normals[k]
        mag = float(np.linalg.norm(n))
        print(f"[Pick]   slot {s:>7d}  vert {int(v):>6d}  "
              f"n=({n[0]:+.4f}, {n[1]:+.4f}, {n[2]:+.4f})  |n|={mag:.4f}")


def _stiffness_block(sim, v, dt, n_v, n_t):
    """
    The TRUE 3x3 block of the operator CG actually solves, at one vertex.

    WHY A BLOCK AND NOT A NUMBER. Every other support figure here is a scalar:
    live tet count, live volume, mass, and `_diag_K`, which is
    component-independent by construction. A scalar can say a vertex is SOFT.
    It cannot say the vertex is soft about ONE AXIS and stiff about the other
    two, which is a hinge, and a hinge is what lets a vertex twist freely under
    a drag while its position looks held. Corotational FEM has an exact zero
    mode for rigid rotation, so a vertex whose remaining support cannot resist
    rotation about some axis is free in that direction at no elastic cost --
    the mechanism already recorded for the single-active-tet case in
    thesis-report/TODO.md (TODO-HINGE) and in the --hinge-fix comment in
    examples/fem_cut.py. The detector used there is a COUNT of active tets, so
    it sees a vertex with one tet and misses a vertex with two small, nearly
    coplanar ones. This sees both, because it measures the operator instead of
    counting its inputs.

    HOW. A*e is one column of A. Setting the CG direction field to a unit
    perturbation at v and zero everywhere else, then reading the response at v,
    gives column d of A_vv; three of those give the block. This is the same
    one-column-at-a-time use of _matmul the tests already rely on, and its
    docstring says so.

    SAFE TO CALL BETWEEN STEPS. It writes _p and _mul_ans, which are CG
    scratch: _cg recomputes _mul_ans from the current velocities and _pcg_init
    overwrites _p at the start of every step, so nothing persists. It reads the
    tangent cache left by the last step, which is the point -- this is the
    operator that step actually solved, not a fresh one.

    COST. Three full matmuls over the whole mesh per vertex. Tens of
    milliseconds on the bunny, which is nothing for a mouse click and would be
    far too much per frame.
    """
    _shape = sim._p.shape
    cap = int(_shape[0] if isinstance(_shape, (tuple, list)) else _shape)
    probe = np.zeros((cap, 3), dtype=np.float32)
    A = np.zeros((3, 3), dtype=np.float64)
    for d in range(3):
        probe[:] = 0.0
        probe[v, d] = 1.0
        sim._p.from_numpy(probe)
        sim._matmul(sim._mul_ans, sim._p, float(dt), int(n_v), int(n_t))
        A[:, d] = sim._mul_ans.to_numpy()[v].astype(np.float64)
    return A


def _report_hinge(sim, v, m, fx, dt, pos, nbrs,
                  v_open=None, impulse_dir=None, observed_disp=None):
    """
    Print the anisotropy of the vertex's stiffness, its softest axis, and how
    that axis compares with its own inertia over one step.

    READ IT AGAINST A CONTROL, NOT AGAINST A THRESHOLD. A well-supported
    interior vertex in the same dump is the control: if it also comes back
    strongly anisotropic then the measurement is wrong and nothing it says
    about the suspect counts. The verdict line below is a hint, not evidence.

    v_open, impulse_dir and observed_disp turn the anisotropy into a test
    against the symptom rather than a number to admire. The opening impulse is
    applied by `advance_blade` as a VELOCITY increment of `opening_speed`
    along +-cut_normal, given to every newly broken seam vertex alike,
    with no regard for how much support that vertex has left. So the
    excursion it buys is v0/omega along an axis, with omega = sqrt(k/m) for
    that axis, and the question a dent poses is whether any axis is soft
    enough to let the measured displacement happen. A dent an order of
    magnitude past what the diagonal stiffness allows needs a soft axis to
    explain it, and the impulse can only excite an axis it has a component
    along, which is why the alignment with impulse_dir is printed too.
    """
    if fx == 1:
        print(f"[Pick]     hinge: vert is FIXED -- _matmul uses an identity "
              f"row for it, so there is no stiffness block to measure")
        return
    A3 = _stiffness_block(sim, v, dt, sim.n_verts, sim.n_tets)
    nrm = float(np.linalg.norm(A3))
    asym = (float(np.linalg.norm(A3 - A3.T)) / nrm) if nrm > 0.0 else 0.0
    # A = M - dt^2 K, and the K in that expression is df/dx, which is NEGATIVE
    # definite for a stable material. Report the positive stiffness -df/dx =
    # (A - m I) / dt^2 instead, so "small" means "weakly held" and a negative
    # eigenvalue is a real fault rather than the normal sign.
    K3 = (0.5 * (A3 + A3.T) - m * np.eye(3)) / (dt * dt)
    w, V = np.linalg.eigh(K3)          # ascending
    soft, mid, stiff = (float(w[0]), float(w[1]), float(w[2]))
    axis = V[:, 0]
    ratio = (stiff / soft) if soft > 0.0 else float('inf')
    # dt^2 k / m is the only scale-free way to ask "is this direction held?":
    # below 1 the vertex is inertia-dominated over a step and the material has
    # effectively no say in where it goes along that axis.
    r_soft = (dt * dt * soft / m) if m > 0.0 else float('inf')
    r_stiff = (dt * dt * stiff / m) if m > 0.0 else float('inf')
    print(f"[Pick]     hinge: K eigenvalues = {soft:.4e} {mid:.4e} {stiff:.4e}"
          f"  anisotropy={ratio:.3g}  (asym={asym:.1e})")
    print(f"[Pick]     hinge: softest axis=({axis[0]:+.4f}, {axis[1]:+.4f}, "
          f"{axis[2]:+.4f})  dt^2*k/m along it={r_soft:.3g} "
          f"(stiffest {r_stiff:.3g})")

    # ---- Does the impulse explain the displacement? -------------------------
    # The dent only appears when something moves, so the test is whether the
    # opening impulse can carry this vertex as far as it has actually gone.
    # A velocity v0 against a stiffness k on a mass m travels about
    # v0 * sqrt(m/k) = v0/omega before the material arrests it.
    if v_open is not None and float(v_open) > 0.0 and m > 0.0:
        v0 = float(v_open)
        exc = {}
        for nm, kk in (('softest', soft), ('stiffest', stiff)):
            exc[nm] = (v0 * math.sqrt(m / kk)) if kk > 0.0 else float('inf')
        # The soft/stiff excursions are kept computed for the fallback below
        # but not printed: the stiffness along the impulse supersedes them,
        # because that is the only direction anything pushed.
        k_imp = None
        if impulse_dir is not None:
            d = np.asarray(impulse_dir, dtype=np.float64)
            dn = float(np.linalg.norm(d))
            if dn > 1e-12:
                d = d / dn
                cosa = abs(float(np.dot(d, axis)))
                # THE quantity for this symptom. The impulse is along
                # +-cut_normal and the off-plane displacement is measured
                # along the same axis, so what decides how far the vertex
                # gets is the directional stiffness d^T K d, not the softest
                # eigenvalue and not the scalar diag_K. Reporting an
                # eigenvalue here instead would compare the displacement
                # against a direction nothing pushed along.
                k_imp = float(d @ K3 @ d)
                exc_imp = ((v0 * math.sqrt(m / k_imp)) if k_imp > 0.0
                           else float('inf'))
                print(f"[Pick]     hinge: along the impulse k={k_imp:.4e}, "
                      f"arrests v0={v0:.3g} after {exc_imp:.4g}; "
                      f"|cos| to softest axis={cosa:.3f}"
                      f"{' (drives it)' if cosa > 0.5 else ' (barely excites it)'}")
        if observed_disp is not None and float(observed_disp) > 0.0:
            od = float(observed_disp)
            k_need = m * (v0 / od) ** 2
            # A cut-made vert is born ON the plane, so off-plane distance is
            # its travel since the cut, bulk motion of its half included.
            print(f"[Pick]     hinge: off-plane {od:.4g}, which needs "
                  f"k={k_need:.3e} to stop there")
            if k_imp is not None and k_imp > 0.0:
                # One honest comparison, in the direction that was pushed.
                if k_imp <= k_need * 1.5:
                    print(f"[Pick]     >> impulse alone accounts for it "
                          f"(k_impulse {k_imp:.3e} <= {k_need:.3e}); no hinge "
                          f"needed. Check the control vert for bulk motion")
                else:
                    print(f"[Pick]     >> impulse does NOT account for it: "
                          f"{k_imp / k_need:.1f}x too stiff along the push, "
                          f"so one impulse stops short. Suspect re-excitation "
                          f"over frames, a moved rest shape, or a constraint")
            elif exc['stiffest'] < od <= exc['softest']:
                print(f"[Pick]     >> no impulse direction was given, but "
                      f"only the soft axis could reach this far: too far for "
                      f"the stiff directions, within reach along the soft one")

    if soft <= 0.0:
        print(f"[Pick]     >> NEGATIVE stiffness eigenvalue: this vertex "
              f"contributes an indefinite block to A, which CG is not valid "
              f"for; check against --tangent-trace")
    elif ratio > 100.0 and r_soft < 1.0:
        print(f"[Pick]     >> HINGE: {ratio:.0f}x stiffer across than along "
              f"the soft axis, and inertia-dominated along it. Expect free "
              f"rotation about that axis under load. Compare with a "
              f"well-supported vert in this same dump before believing it")
    elif r_stiff < 1.0:
        print(f"[Pick]     >> BALLISTIC: dt^2*k/m is under 1 in EVERY "
              f"direction, so over one step inertia beats the material "
              f"everywhere, not just about one axis. This vertex keeps "
              f"whatever velocity it is given")
    elif r_soft < 1.0:
        print(f"[Pick]     >> inertia-dominated along its softest axis "
              f"(dt^2*k/m = {r_soft:.3g}): the material cannot pull it back "
              f"within a step in that direction")
    # Geometric cross-check, for context only: where can support come from at
    # all? If the directions to the live neighbours span a line or a thin fan,
    # the smallest singular value marks the direction nothing pulls from.
    if nbrs is not None and len(nbrs) >= 2:
        D = pos[nbrs].astype(np.float64) - pos[v].astype(np.float64)
        n = np.linalg.norm(D, axis=1)
        D = D[n > 0.0] / n[n > 0.0][:, None]
        if len(D) >= 2:
            sv = np.linalg.svd(D, compute_uv=False)
            sv = np.pad(sv, (0, max(0, 3 - len(sv))))
            # Context only, so it earns a line only when it says something:
            # a third singular value well below the first means the live
            # neighbours lie near one plane and cannot brace the vertex out
            # of it. Printed when that ratio is under a fifth.
            if sv[0] > 1e-9 and sv[2] / sv[0] < 0.2:
                print(f"[Pick]     hinge: live-neighbour directions "
                      f"({len(D)}) singular values {sv[0]:.3f} {sv[1]:.3f} "
                      f"{sv[2]:.3f}: support lies near ONE PLANE, so it "
                      f"cannot brace this vertex out of that plane")


def _report_opening(comp, v, cut_normal, vv, notes=None):
    """
    Is this vertex on the receiving end of the opening impulse?

    THE QUESTION THIS ANSWERS. The opening is a VELOCITY added to the two
    halves of a broken seam pair, not a force. A stiffness-dominated vertex
    turns that into deformation of its neighbourhood inside one step. A vertex
    with dt^2 k / m below 1 keeps it instead, so successive ramp frames stack.
    The velocity field alone cannot tell those apart, because a vertex that was
    pushed and a vertex that was dragged both just look fast. The delivered
    total can.

    Prints nothing but facts: seam membership and role, side label, what the
    ramp still owes it, and the signed normal velocity actually delivered so
    far against the normal velocity it currently carries.
    """
    method = comp.method
    pairs = getattr(method, '_seam_pairs', None) or []
    roles = []
    for p in pairs:
        try:
            if int(p.get('v_above', -1)) == v:
                roles.append(('above', p))
            elif int(p.get('v_below', -1)) == v:
                roles.append(('below', p))
        except Exception:
            continue

    if not roles:
        print(f"[Pick]     opening: NOT in any of the {len(pairs)} seam pairs "
              f"-- this vertex is never given opening velocity, so whatever "
              f"moves it comes from its own elements")
    else:
        for role, p in roles[:3]:
            print(f"[Pick]     opening: seam pair role={role.upper()} "
                  f"broken={bool(p.get('broken'))} "
                  f"travel_dist={float(p.get('travel_dist', float('nan'))):.4f} "
                  f"partner={int(p.get('v_below' if role == 'above' else 'v_above', -1))}")
        if len(roles) > 3:
            print(f"[Pick]     opening: ... and {len(roles) - 3} more pairs")

    # Side label, which is what the physics actually groups the halves by --
    # not the geometric sign of dist_to_plane, which is float noise near the
    # plane (see the master-picking comment in _build_sliver_and_orphan_data).
    # Folded into the delivered line below rather than given a line of its own,
    # which it did not earn at one integer per vertex.
    _sl = getattr(method, '_full_side_label', None)
    _sl_str = (f" side_label={int(_sl[v])}"
               if (_sl is not None and v < len(_sl)) else "")

    # What the ramp still owes it.
    q = getattr(method, '_opening_ramp_queue', None) or []
    e2p = {}
    for p in pairs:
        e = p.get('edge')
        if e is not None:
            e2p[e] = (int(p.get('v_above', -1)), int(p.get('v_below', -1)))
    pend = []
    for entry in q:
        hit = False
        if 'edges' in entry:
            for e in entry['edges']:
                pr = e2p.get(e)
                if pr is not None and v in pr:
                    hit = True
                    break
        else:
            hit = (v in np.asarray(entry.get('above', [])).tolist()
                   or v in np.asarray(entry.get('below', [])).tolist())
        if hit:
            pend.append((float(entry['step_speed']), int(entry['left'])))
    if pend:
        tot = sum(s * n for s, n in pend)
        print(f"[Pick]     opening: {len(pend)} ramp entr(y/ies) still "
              f"targeting it, {tot:+.4f} of normal velocity still to come")

    # Delivered so far, against what it is currently carrying.
    s = getattr(method, '_opening_imp_sum', None)
    c = getattr(method, '_opening_imp_cnt', None)
    if s is None:
        # NOT "none was delivered". The accumulator is created on the first
        # logged delivery, so its absence means nothing has been logged, which
        # is a different claim: a path that delivers without logging reads
        # exactly the same here. Say which this is.
        #
        # It is a session-wide fact, so it is said once per dump rather than
        # once per vertex.
        if notes is None or 'imp' not in notes:
            print(f"[Pick]     opening: no opening impulse RECORDED this "
                  f"session (session-wide). That means none was logged, not "
                  f"necessarily that none was delivered; check that the path "
                  f"taken calls _log_opening_impulse")
            if notes is not None:
                notes.add('imp')
    elif v < len(s):
        vn = float(np.dot(vv, cut_normal)) if cut_normal is not None else float('nan')
        print(f"[Pick]     opening: delivered {float(s[v]):+.4f} along the "
              f"normal over {int(c[v])} frame(s); now carries {vn:+.4f} "
              f"along it{_sl_str}")
        if int(c[v]) == 0:
            print(f"[Pick]     >> never received an opening impulse")
        elif abs(vn) > 0.5 * abs(float(s[v])) and abs(float(s[v])) > 1e-6:
            print(f"[Pick]     >> KEEPING THE PUSH: still carrying "
                  f"{100.0 * abs(vn / float(s[v])):.0f}% of everything the "
                  f"opening ever gave it, which is what a vertex with "
                  f"dt^2*k/m under 1 does -- a held vertex sheds it into its "
                  f"neighbours within a step")


def _report_patch_modes(comp, v, sup, pos, mass, fixed, dt, n_orig, n_split,
                        seen=None):
    """
    The softest way the vertex's local cluster can move, and whether that way
    is a rotation.

    WHY NOT THE SINGLE-VERTEX BLOCK. _report_hinge measures A_vv, which asks
    how hard it is to push ONE vertex while everything else is held. That
    cannot see a small group of elements swinging as a unit, which is exactly
    what "it moves in a circle" describes and exactly what a drag excites --
    the drag moves the whole neighbourhood, so a pick during one shows a
    translating patch rather than the mode.

    WHY IT NEEDS NO CATCHING. A free mode is a property of the stiffness, not
    of the motion, so it is there at rest. That matters here because the
    motion decays too fast to pick mid-flight.

    HOW. Take the vertex plus everything sharing a live tet with it. Probe
    _matmul with a unit perturbation at each of those 3N degrees of freedom to
    assemble the exact sub-block of A for the group, with the rest of the mesh
    held. Back out the stiffness, eigendecompose, and take the lowest
    eigenvector. Then least-squares fit an infinitesimal rigid motion
    u_i = t + w x (x_i - c) to it: if most of the mode is explained by that
    fit with a dominant w, the cluster is hinging and w is the axis.

    Fixed vertices are left out of the group: _matmul gives them identity
    rows, which would enter the block as an arbitrary unit stiffness and
    swamp the spectrum.
    """
    if sup is None:
        return
    (_tets_all, _live, _n_live_at, _n_inert_at, _vol_at, _floor, _dK) = sup
    rows = np.where((_tets_all == v).any(axis=1))[0]
    lrows = rows[_live[rows]]
    if len(lrows) == 0:
        return
    grp = np.unique(_tets_all[lrows].ravel())
    grp = grp[(grp >= 0) & (grp < len(pos))]
    if fixed is not None:
        grp = grp[np.asarray(fixed)[grp] == 0]
    if v not in grp or len(grp) < 2:
        print(f"[Pick]     patch modes: group too small after dropping fixed "
              f"verts ({len(grp)})")
        return
    if len(grp) > 24:                      # 72 matmuls is already a long click
        print(f"[Pick]     patch modes: group of {len(grp)} is too large to "
              f"probe interactively; skipped")
        return

    # Verts of one face usually share a cluster, so without this the identical
    # eight-line report is printed once per vertex AND the 3N matmuls behind
    # it are repeated. Three verts of a 5-group cost 45 matmuls to say the
    # same thing twice.
    key = tuple(int(g) for g in grp)
    if seen is not None:
        if key in seen:
            print(f"[Pick]     patch modes: same {len(grp)}-vert group as "
                  f"vert {seen[key]} above; not re-probed")
            return
        seen[key] = int(v)

    sim = comp.simulator
    N = len(grp)
    _shape = sim._p.shape
    cap = int(_shape[0] if isinstance(_shape, (tuple, list)) else _shape)
    probe = np.zeros((cap, 3), dtype=np.float32)
    A = np.zeros((3 * N, 3 * N), dtype=np.float64)
    for j in range(N):
        for d in range(3):
            probe[:] = 0.0
            probe[int(grp[j]), d] = 1.0
            sim._p.from_numpy(probe)
            sim._matmul(sim._mul_ans, sim._p, float(dt),
                        int(sim.n_verts), int(sim.n_tets))
            resp = sim._mul_ans.to_numpy()
            A[:, 3 * j + d] = resp[grp].reshape(-1).astype(np.float64)

    A = 0.5 * (A + A.T)
    Mdiag = np.repeat(np.asarray(mass, dtype=np.float64)[grp], 3)
    K = (A - np.diag(Mdiag)) / (dt * dt)
    w_eig, V = np.linalg.eigh(K)

    print(f"[Pick]     patch modes: group of {N} verts "
          f"({', '.join(str(int(g)) for g in grp)})")
    print(f"[Pick]       3 softest stiffnesses = {w_eig[0]:.4e} "
          f"{w_eig[1]:.4e} {w_eig[2]:.4e}   stiffest = {w_eig[-1]:.4e}")
    if w_eig[0] > 0.0:
        print(f"[Pick]       softest/stiffest = {w_eig[0] / w_eig[-1]:.3e}"
              f"   gap to 2nd = {w_eig[1] / w_eig[0]:.3g}x")
    else:
        print(f"[Pick]       softest eigenvalue is NON-POSITIVE "
              f"({w_eig[0]:.4e}): this group contributes an indefinite block")

    u = V[:, 0].reshape(N, 3)
    X = np.asarray(pos, dtype=np.float64)[grp]
    c = X.mean(axis=0)
    R = X - c
    # u_i = t + w x r_i = t - [r_i]x w, solved for [t; w] in one lstsq.
    Mfit = np.zeros((3 * N, 6), dtype=np.float64)
    for i in range(N):
        Mfit[3 * i:3 * i + 3, 0:3] = np.eye(3)
        rx, ry, rz = R[i]
        Mfit[3 * i:3 * i + 3, 3:6] = -np.array([[0.0, -rz, ry],
                                                [rz, 0.0, -rx],
                                                [-ry, rx, 0.0]])
    sol, *_ = np.linalg.lstsq(Mfit, u.reshape(-1), rcond=None)
    pred = Mfit @ sol
    tot = float(np.dot(u.reshape(-1), u.reshape(-1)))
    expl = (float(np.dot(pred, pred)) / tot) if tot > 0 else 0.0
    tvec, wvec = sol[:3], sol[3:]
    tn, wn = float(np.linalg.norm(tvec)), float(np.linalg.norm(wvec))
    amp = np.linalg.norm(u, axis=1)
    worst = int(np.argmax(amp))
    print(f"[Pick]       softest mode amplitudes: "
          f"{'  '.join(f'{int(grp[i])}:{amp[i]:.3f}' for i in range(N))}")
    print(f"[Pick]       rigid fit of that mode explains {100.0 * expl:.0f}% "
          f"(translation |t|={tn:.3f}, rotation |w|={wn:.3f})")
    if wn > 1e-9:
        ax = wvec / wn
        print(f"[Pick]       rotation axis=({ax[0]:+.4f}, {ax[1]:+.4f}, "
              f"{ax[2]:+.4f})")
    if expl > 0.7 and wn > 2.0 * tn:
        print(f"[Pick]     >> HINGE AT THE CLUSTER: the softest mode of this "
              f"group is {100.0 * expl:.0f}% a rigid rotation about the axis "
              f"above, led by vert {int(grp[worst])}. That is a swing of the "
              f"whole patch, which A_vv alone cannot see")
    elif expl > 0.7:
        print(f"[Pick]     >> the softest mode is {100.0 * expl:.0f}% rigid "
              f"but mostly TRANSLATION, so the patch drifts as a block "
              f"rather than hinging")
    else:
        print(f"[Pick]     >> the softest mode is not rigid "
              f"({100.0 * expl:.0f}%): the patch deforms rather than swings, "
              f"so 'hinge' is the wrong description")


def _report_live_tets(comp, v, sup, n_orig, n_split, pos, cut_normal,
                      cut_origin, orphan_map=None, fixed=None):
    """
    List the vertex's surviving live elements, with which side of the cut each
    of their vertices is on.

    WHAT IT IS LOOKING FOR. After a cut the two halves should share no element.
    If a live tet has vertices on BOTH sides, the halves are still welded at
    this point, and the opening -- which drives the halves apart at
    opening_speed -- is stretching that one element every frame and pulling its
    vertices back across the cut. That is the only thing that explains a vertex
    pushed +5.0 outward sitting 0.085 BEHIND its own half and still moving
    inward.

    Side is reported two ways on purpose. `side_label` is what the physics
    groups the halves by, stamped at cut time and stable near the plane.
    `dist_to_plane` is the raw geometry and is float noise within a hair of the
    plane. They should agree away from the plane; where they do not, say so
    rather than pick one.
    """
    if sup is None:
        return
    (_tets_all, _live, _n_live_at, _n_inert_at, _vol_at, _floor, _dK) = sup
    rows = np.where((_tets_all == v).any(axis=1))[0]
    lrows = rows[_live[rows]]
    if len(lrows) == 0:
        print(f"[Pick]     live tets: NONE -- this vertex has no elastic "
              f"support at all and is moved only by whatever drives it "
              f"kinematically")
        return
    sl = getattr(comp.method, '_full_side_label', None)
    try:
        W = comp.simulator._W.to_numpy()
    except Exception:
        W = None
    n_phys = int(pos.shape[0])      # active verts; past this is render-only
    gate_held = getattr(comp.method, '_gate_held', None)
    print(f"[Pick]     live tets ({len(lrows)}):")
    crossed = 0
    driven = {}
    n_orig_verts = 0
    for c in lrows[:8]:
        vs = _tets_all[c]
        parts = []
        sides = []
        for u in vs:
            u = int(u)
            cls = _classify_vert(u, n_orig, n_split, n_phys)
            s = int(sl[u]) if (sl is not None and u < len(sl)) else 0
            d = float('nan')
            if cut_normal is not None and u < len(pos):
                d = float(np.dot(pos[u] - cut_origin, cut_normal))
            # Is this corner driven kinematically rather than by the solve?
            # Any of these overrides the element's own elastic response, and
            # a kinematic constraint always wins (fork commit 6f0f368).
            tag = ''
            if orphan_map is not None and u in orphan_map:
                tag += f" ORPH(m={orphan_map[u][0]})"
                driven[u] = 'orphan'
            if gate_held is not None and u < len(gate_held) and gate_held[u]:
                tag += " GATED"
                driven.setdefault(u, 'gated')
            if fixed is not None and u < len(fixed) and int(fixed[u]) == 1:
                tag += " FIXED"
                driven.setdefault(u, 'fixed')
            sides.append(s)
            if cls == 'ORIG':
                n_orig_verts += 1
            parts.append(f"{u}[{cls[:4]} side={s:+d} d={d:+.4f}{tag}]")
        uniq = set(s for s in sides if s != 0)
        flag = ''
        if len(uniq) > 1:
            crossed += 1
            flag = '   <-- SPANS BOTH SIDES'
        wv = float(W[c]) if W is not None and c < len(W) else float('nan')
        print(f"[Pick]       tet #{int(c)} W={wv:.3e}{flag}")
        print(f"[Pick]         {'  '.join(parts)}")
    if len(lrows) > 8:
        print(f"[Pick]       ... and {len(lrows) - 8} more")
    if crossed > 0:
        print(f"[Pick]     >> WELDED: {crossed} of this vertex's {len(lrows)} "
              f"live tets span both sides of the cut. The opening is pulling "
              f"those apart at full separation speed every frame, which is a "
              f"force dragging this vertex back across the plane")
    # The two negatives below are the normal case and were costing three lines
    # per vertex to say nothing happened. They are collapsed into one summary
    # line at the end instead of dropped, because a check that prints nothing
    # on success makes "it passed" and "it never ran" the same output.
    _clean = []
    if crossed <= 0:
        _clean.append('no tet spans the cut')
    # The documented steady-pull mechanism: a kinematically driven corner of a
    # LIVE element leaves that element's elastic force unbalanced, and the
    # reaction is pumped into its free neighbours every frame. Measured in
    # fork commit 6f0f368 at |F| = 288 on a mass of 2.6e-3, dragging whole
    # islands. If this vertex is free and shares a live tet with such a
    # corner, it is one of those neighbours.
    others = {u: w for u, w in driven.items() if u != v}
    if others:
        _lst = ', '.join(f"{u}({w})" for u, w in sorted(others.items()))
        print(f"[Pick]     >> KINEMATIC NEIGHBOUR: this vertex shares a LIVE "
              f"tet with {_lst}. That corner is written every frame, so the "
              f"tet's force is unbalanced and the reaction lands here -- a "
              f"steady one-way pull, which is what commit 6f0f368 measured")
    else:
        _clean.append('no slaved corner')
    _clean.append(f"{n_orig_verts}/{4 * min(len(lrows), 8)} corners ORIG")
    print(f"[Pick]     >> attachment: {', '.join(_clean)}")


def _dump_vertex_states(comp, vert_indices, n_orig=None, n_split=None):
    sim = comp.simulator
    pos = comp.method.get_positions()
    vel = comp.method.get_velocities()
    cut_normal = None
    cut_origin = None
    if comp._cut_normal is not None:
        cut_normal = np.asarray(comp._cut_normal, dtype=np.float32)
        cut_origin = np.asarray(comp.cut_plane_origin, dtype=np.float32)
    try:
        mass = sim._masses.to_numpy()[:sim.n_verts]
    except Exception:
        mass = None
    try:
        fixed = sim._fixed.to_numpy()[:sim.n_verts]
    except Exception:
        fixed = None

    # Springs: dict from vert -> list of (spring_idx, partner, k, r, current_len)
    sa = getattr(sim, '_sa', None)
    sb = getattr(sim, '_sb', None)
    sr = getattr(sim, '_sr', None)
    sk = getattr(sim, '_sk', None)

    # Orphan slaving: the OLD (spring-mass) path stores a dict in
    # _orphan_constraints; the PROGRESSIVE FEM path stores parallel arrays
    # (_orphan_ids / _orphan_masters / _orphan_offsets). Merge both so the
    # half-check below fires regardless of path.
    orphan_map = dict(getattr(comp.method, '_orphan_constraints', {}) or {})
    _oids = getattr(comp.method, '_orphan_ids', None)
    _omas = getattr(comp.method, '_orphan_masters', None)
    _offs = getattr(comp.method, '_orphan_offsets', None)
    if _oids is not None and len(_oids) > 0 and _omas is not None:
        for i in range(len(_oids)):
            oid = int(_oids[i])
            if oid in orphan_map:
                continue
            off = (_offs[i] if _offs is not None and i < len(_offs)
                   else np.zeros(3, dtype=np.float32))
            orphan_map[oid] = (int(_omas[i]), off)

    # ---- Support diagnostic: how strongly is each vertex actually held? ----
    # A cut-made vertex can keep one tiny live element and so clear the orphan
    # floor (median live tet volume * 1e-4, recomputed here to match
    # _build_sliver_and_orphan_data) by orders of magnitude while carrying a
    # small fraction of its neighbours' mass. Equal nodal force then
    # accelerates it that many times harder and the face it sits on shears out
    # of the surface. These numbers tell that apart from a force spike, which
    # would show up as a large force rather than as a small mass.
    sup = None
    try:
        _nt = sim.n_tets
        _nv = sim.n_verts
        _tets_all = sim._tets.to_numpy()[:_nt]
        _W_all = sim._W.to_numpy()[:_nt]
        _ok = (_tets_all >= 0).all(axis=1) & (_tets_all < _nv).all(axis=1)
        _live = (_W_all > 0.0) & _ok
        _n_live_at = np.zeros(_nv, dtype=np.int64)
        _n_inert_at = np.zeros(_nv, dtype=np.int64)
        np.add.at(_n_live_at, _tets_all[_live].ravel(), 1)
        np.add.at(_n_inert_at, _tets_all[_ok & ~_live].ravel(), 1)
        _vol_at = np.zeros(_nv, dtype=np.float64)
        np.add.at(_vol_at, _tets_all[_live].ravel(),
                  np.repeat(_W_all[_live].astype(np.float64), 4) / 4.0)
        _floor = (float(np.median(_W_all[_live])) * 1e-4) if _live.any() else 0.0
        try:
            _dK = sim._diag_K.to_numpy()[:_nv]
        except Exception:
            _dK = None
        sup = (_tets_all, _live, _n_live_at, _n_inert_at, _vol_at, _floor, _dK)
    except Exception as _e:
        print(f"[Pick] support diagnostic skipped ({_e})")

    print(f"[Pick] Per-vertex state:")
    _patch_seen = {}        # cluster key -> the vert that already reported it
    _dump_notes = set()     # session-wide notes already said once this dump
    for v in sorted(vert_indices):
        if v >= sim.n_verts:
            print(f"[Pick]   vert {v}: outside active range (render-only dup?)")
            continue
        p = pos[v]; vv = vel[v]
        m = float(mass[v]) if mass is not None else float('nan')
        fx = int(fixed[v]) if fixed is not None else -1
        is_orphan = v in orphan_map
        orphan_str = ""
        if is_orphan:
            master, offset = orphan_map[v]
            orphan_str = f" ORPHAN(master={master}, offset=({offset[0]:+.4f},{offset[1]:+.4f},{offset[2]:+.4f}))"
        print(f"[Pick]   vert {v:>6d}: "
              f"pos=({p[0]:+.4f}, {p[1]:+.4f}, {p[2]:+.4f}) "
              f"vel=({vv[0]:+.4f}, {vv[1]:+.4f}, {vv[2]:+.4f}) "
              f"mass={m:.4e} fixed={fx}{orphan_str}")

        if sup is not None:
            (_tets_all, _live, _n_live_at, _n_inert_at,
             _vol_at, _floor, _dK) = sup
            _rows = np.where((_tets_all == v).any(axis=1))[0]
            _lrows = _rows[_live[_rows]]
            _nb = (np.setdiff1d(_tets_all[_lrows].ravel(), [v])
                   if len(_lrows) else np.array([], dtype=np.int64))
            _nb = _nb[(_nb >= 0) & (_nb < sim.n_verts)]
            _m_nb = (float(np.median(mass[_nb]))
                     if (mass is not None and len(_nb)) else float('nan'))
            _ratio = (_m_nb / m) if m > 0.0 else float('inf')
            _over = (_vol_at[v] / _floor) if _floor > 0.0 else float('inf')
            _k = float(_dK[v]) if _dK is not None else float('nan')
            # One line. The mass ratio used to have its own, and the
            # orphan-floor multiple is only interesting when it is small, so
            # it is shown only when the vertex is within 100x of the floor.
            _fl = (f" floor_x{_over:.0f}" if _over < 100.0 else "")
            print(f"[Pick]     support: live_tets={int(_n_live_at[v])} "
                  f"inert_tets={int(_n_inert_at[v])} "
                  f"live_vol={_vol_at[v]:.3e}{_fl} diag_K={_k:.3e} "
                  f"mass {_ratio:.1f}x lighter than nbr median")
            # Directional support. Every line above this one is a scalar and
            # so cannot distinguish "weakly held" from "free about one axis".
            try:
                # The impulse this vertex was actually given, and how far it
                # has actually gone, so the stiffness can be tested against
                # the symptom instead of read on its own.
                _vopen, _idir, _odisp = None, None, None
                _mth = getattr(comp, 'method', None)
                _prm = getattr(_mth, '_params', None)
                if isinstance(_prm, dict):
                    _vopen = float(_prm.get('opening_speed', 0.0) or 0.0)
                _idir = cut_normal
                # An INTER or seam-DUP vertex is BORN on the cut plane, so its
                # distance from that plane is its displacement since the cut.
                # It includes any bulk motion of the half it sits on, which is
                # what the well-supported control vertex is for.
                if (cut_normal is not None and cut_origin is not None
                        and n_orig is not None and int(v) >= int(n_orig)):
                    _cn = cut_normal.astype(np.float64)
                    _nn = float(np.linalg.norm(_cn))
                    if _nn > 1e-12:
                        _odisp = abs(float(np.dot(
                            pos[v].astype(np.float64)
                            - cut_origin.astype(np.float64), _cn / _nn)))
                _report_hinge(sim, int(v), m, fx,
                              float(getattr(comp, 'time_step', 0.01)),
                              pos, _nb, v_open=_vopen, impulse_dir=_idir,
                              observed_disp=_odisp)
            except Exception as _e:
                print(f"[Pick]     hinge: measurement skipped ({_e})")

            # Drift, measured rather than inferred: how fast is this vertex
            # leaving the neighbourhood it is supposed to move with, and is
            # that excess aligned with the cut normal (which would point at
            # the opening impulse as its source) or across it?
            if len(_nb) > 0:
                _vn = vel[_nb].mean(axis=0)
                _dv = vv - _vn
                _s = float(np.linalg.norm(_dv))
                _sn = float(np.linalg.norm(_vn))
                _rel = (_s / _sn) if _sn > 1e-12 else float('inf')
                _al = ''
                if cut_normal is not None:
                    _nd = float(np.dot(_dv, cut_normal))
                    _tan = float(np.linalg.norm(_dv - _nd * cut_normal))
                    _al = (f"  along cut normal={_nd:+.4f} "
                           f"in-plane={_tan:.4f}")
                # Only worth a line when it is non-zero. On a settled mesh
                # every vertex prints +0.0000 and the line is pure noise; the
                # interesting case is a vertex moving against its own
                # neighbourhood.
                if _s > 1e-4:
                    print(f"[Pick]     drift: v - mean(live nbr v) = "
                          f"({_dv[0]:+.4f}, {_dv[1]:+.4f}, {_dv[2]:+.4f}) "
                          f"|{_s:.4f}| = {_rel:.1f}x the neighbourhood speed"
                          f"{_al}")

            # Where a normal-aligned push would have to come from.
            try:
                _report_opening(comp, int(v), cut_normal, vv,
                                notes=_dump_notes)
            except Exception as _e:
                print(f"[Pick]     opening: report skipped ({_e})")

            # And what is still physically attached to it, by side. Two lines
            # per tet, so a well-supported vertex spends twenty lines proving
            # it is fine. The listing exists to show WHICH elements are left
            # when few are, which is the only case it informs; above the
            # threshold the support line and the anisotropy already said it.
            if int(_n_live_at[v]) <= 6:
                try:
                    _report_live_tets(comp, int(v), sup, n_orig, n_split, pos,
                                      cut_normal, cut_origin,
                                      orphan_map=orphan_map, fixed=fixed)
                except Exception as _e:
                    print(f"[Pick]     live tets: report skipped ({_e})")
            else:
                print(f"[Pick]     live tets: {int(_n_live_at[v])}, not "
                      f"listed (well supported)")

            # Collective modes, but only for the weakly held verts that are
            # actually suspects: a well-supported vert pulls in a 20-vertex
            # group and 60 matmuls, which turns a click into a stall.
            if int(_n_live_at[v]) <= 6:
                try:
                    _report_patch_modes(
                        comp, int(v), sup, pos, mass, fixed,
                        float(getattr(comp, 'time_step', 0.01)),
                        n_orig, n_split, seen=_patch_seen)
                except Exception as _e:
                    print(f"[Pick]     patch modes: skipped ({_e})")
            else:
                print(f"[Pick]     patch modes: skipped "
                      f"({int(_n_live_at[v])} live tets, well supported)")

        # Half-consistency diagnostic for orphans
        if is_orphan and cut_normal is not None and n_orig is not None and n_split is not None:
            master, _ = orphan_map[v]
            d_orph = float(np.dot(p - cut_origin, cut_normal))
            mp = pos[master] if master < sim.n_verts else None
            if mp is None:
                print(f"[Pick]     >> master {master} out of range")
            else:
                d_mast = float(np.dot(mp - cut_origin, cut_normal))
                # Setup-time label per matcher's rule (INTER=+1, DUP=-1, ORIG=sign(pos.n))
                if n_orig <= v < n_split:
                    orph_label = +1
                    label_reason = "INTER"
                elif v >= n_split:
                    orph_label = -1
                    label_reason = "DUP"
                else:
                    orph_label = int(np.sign(d_orph)) if abs(d_orph) > 1e-6 else 0
                    label_reason = f"ORIG(sign(pos.n)={d_orph:+.4f})"
                # Master's current-side (live position)
                mast_side = int(np.sign(d_mast)) if abs(d_mast) > 1e-6 else 0
                # Verdict
                if orph_label == 0:
                    verdict = "ON-PLANE (fallback)"
                elif mast_side == 0:
                    verdict = "MASTER-ON-PLANE"
                elif orph_label == mast_side:
                    verdict = "AGREE"
                else:
                    verdict = "*** DISAGREE ***"
                print(f"[Pick]     >> half-check: orph_label={orph_label:+d} "
                      f"({label_reason})  master_side={mast_side:+d} "
                      f"(d_mast={d_mast:+.4f})  d_orph={d_orph:+.4f}  {verdict}")

        # Cutting springs involving this vert
        if sa is not None and len(sa) > 0:
            hits = np.where((sa == v) | (sb == v))[0]
            for si in hits:
                a = int(sa[si]); b = int(sb[si])
                other = b if a == v else a
                op = pos[other] if other < sim.n_verts else None
                if op is not None:
                    cur = float(np.linalg.norm(p - op))
                    print(f"[Pick]     spring #{int(si)}: partner={other} "
                          f"k={float(sk[si]):.3f} rest={float(sr[si]):.6f} "
                          f"current_len={cur:.6f}")


_DROP_REASON_NAMES = {0: "kept", 1: "PURE_ORIG_DROP", 2: "PHANTOM_COLLAR_DROP",
                      3: "COLLAR_RECON_DROP"}
_VERDICT_NAMES = {0: "OUTER", 1: "WOUND", 2: "DROP"}


def _dump_bake_history(method, face_verts, n_orig):
    """
    For an all-ORIG (baked) face after a multi-cut bake, explain its
    carried-surface status using the bake-time evidence stashed by
    _bake_current_state under method._bake_debug (debug_show_dropped runs
    only). Prints: carried-set membership, the cut-N face-table rows that
    matched this triple (verdict / drop reason / bake-time activity), and
    the cut-N superset tets that owned it (W, sliver flag, kept status).
    """
    bd = getattr(method, '_bake_debug', None)
    if bd is None:
        return
    fv = [int(v) for v in face_verts]
    if n_orig is None or any(v >= int(n_orig) for v in fv):
        print("[BakeHist] face has non-ORIG verts (cut-N+1 INTER/DUP); "
              "no bake history for it")
        return

    tri_baked = tuple(sorted(fv))
    carried = getattr(method, '_carried_surf_set', None)
    in_carried = (carried is not None) and (tri_baked in carried)

    used = bd['used_verts']
    old3 = tuple(sorted(int(used[v]) for v in fv))
    key  = (old3[0] << 42) | (old3[1] << 21) | old3[2]

    print(f"[BakeHist] baked triple={tri_baked}  cut-N triple={old3}  "
          f"in_carried_set={in_carried}")

    cache = bd['cache_old']
    fk    = cache['face_keys']
    rows  = np.where(fk == key)[0]
    fp    = cache['face_parent']
    fic   = cache['face_parent_is_crossing']
    faws  = cache['face_active_when_split']
    fverd = cache['face_verdict']
    freas = cache.get('face_dropped_reason')
    smask = bd['split_mask_old']

    n_active_rows = 0
    print(f"[BakeHist] cut-N face-table rows matching: {len(rows)}")
    for r in rows:
        r = int(r)
        parent = int(fp[r])
        active = (not bool(fic[r])) or (bool(smask[parent]) == bool(faws[r]))
        n_active_rows += int(active)
        reason_str = ""
        if freas is not None:
            reason_str = f"  reason={_DROP_REASON_NAMES.get(int(freas[r]), '?')}"
        print(f"[BakeHist]   row={r}  parent_pristine={parent}  "
              f"active_at_bake={active}  "
              f"verdict={_VERDICT_NAMES.get(int(fverd[r]), '?')}{reason_str}")
    print(f"[BakeHist] active rows at bake = {n_active_rows}  "
          f"(count==1 needed for drawable)")

    tets_old = bd['tets_old']
    W_old    = bd['W_old']
    sliver_set = set(int(s) for s in bd['sliver_slots'])
    has = ((tets_old == old3[0]).any(axis=1)
           & (tets_old == old3[1]).any(axis=1)
           & (tets_old == old3[2]).any(axis=1))
    owners = np.where(has)[0]
    print(f"[BakeHist] cut-N superset tets owning the triple: {len(owners)}")
    for t in owners:
        t = int(t)
        w = float(W_old[t])
        tags = []
        tags.append("kept" if w > 0.0 else "dropped-at-bake")
        if t in sliver_set:
            tags.append("SLIVER")
        print(f"[BakeHist]   tet #{t}  verts={tets_old[t].tolist()}  "
              f"W={w:.3e}  [{', '.join(tags)}]")


# ---------------------------------------------------------------------------
# Highlight (per-face color override)
# ---------------------------------------------------------------------------

_PICK_COLOR_FACE = np.array([1.0, 0.15, 0.9], dtype=np.float32)   # magenta
_PICK_COLOR_TET  = np.array([1.0, 0.85, 0.0], dtype=np.float32)   # yellow


def _apply_highlight(comp, mesh_comp, face_row, face_verts, parent_tets, tets_np):
    """Override the color VBO to highlight picked face + parent tet faces.
    Only works when the mesh has a color attribute (--debug-colors mode)."""
    if not getattr(comp, '_face_expanded', False):
        return
    if len(mesh_comp.buffers) <= 3:
        return  # no color buffer
    if comp._debug_colors is None:
        return

    # Rebuild the per-face color array from the debug baseline and stamp the
    # picked face + parent-tet faces.
    face_colors = comp._debug_colors.copy()

    # Highlight the exact picked face
    if face_row < len(face_colors):
        face_colors[face_row] = _PICK_COLOR_FACE

    # Highlight all outer faces that share a full 3-vert subset with the parent tets.
    if parent_tets and comp._outer_faces is not None:
        parent_vert_sets = [set(int(v) for v in tets_np[ti]) for ti in parent_tets]
        outer = np.asarray(comp._outer_faces, dtype=np.int64)
        for i, f in enumerate(outer):
            fv = set(int(v) for v in f)
            for pv in parent_vert_sets:
                if fv.issubset(pv) and i != face_row:
                    face_colors[i] = _PICK_COLOR_TET
                    break

    n_render = min(len(face_colors) * 3,
                    _current_expanded_vertex_count(comp, mesh_comp))
    exp_colors = np.repeat(face_colors, 3, axis=0).astype(np.float32)
    gl.glBindVertexArray(mesh_comp.render_pipeline)
    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, mesh_comp.buffers[3])
    gl.glBufferData(gl.GL_ARRAY_BUFFER, exp_colors.nbytes, exp_colors,
                    gl.GL_DYNAMIC_DRAW)
    gl.glBindVertexArray(0)
    comp._pick_highlight_active = True


def _current_expanded_vertex_count(comp, mesh_comp):
    if comp._debug_colors is None:
        return 0
    return len(comp._debug_colors) * 3


def clear_highlight(comp, mesh_comp):
    """Reset colors to the debug baseline."""
    if not getattr(comp, '_pick_highlight_active', False):
        return
    if not getattr(comp, '_face_expanded', False):
        return
    if len(mesh_comp.buffers) <= 3:
        return
    if comp._debug_colors is None:
        return
    face_colors = comp._debug_colors.copy()
    exp_colors  = np.repeat(face_colors, 3, axis=0).astype(np.float32)
    gl.glBindVertexArray(mesh_comp.render_pipeline)
    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, mesh_comp.buffers[3])
    gl.glBufferData(gl.GL_ARRAY_BUFFER, exp_colors.nbytes, exp_colors,
                    gl.GL_DYNAMIC_DRAW)
    gl.glBindVertexArray(0)
    comp._pick_highlight_active = False
    print("[Pick] highlight cleared")


# ---------------------------------------------------------------------------
# Island drag tool (plain left-click + drag). Grabs the tet under the cursor
# and moves it to follow the cursor on a camera-facing plane; the connected
# island comes along -- ELASTIC via the FEM solve (pin the tet, physics pulls
# the rest) or RIGID (translate the whole connected tet-component). Because it
# follows tet CONNECTIVITY, it separates islands that overlap in space but are
# topologically distinct -- which position-welding could not do.
# ---------------------------------------------------------------------------

def _phys_vert(comp, v, n_active):
    """Map a render-space vertex (which may be a disc-split render dup) back to
    its physical simulator vertex."""
    if v < n_active:
        return int(v)
    dsi = comp._disc_split_phys_idx
    return int(dsi[v - n_active])


def _project_cursor_to_plane(camera_comp, cam_pos, cursor_x, cursor_y,
                             win_w, win_h, plane_pt, plane_n):
    """Intersect the cursor ray with the drag plane (plane_pt, plane_n)."""
    _, d = _build_ray(camera_comp.view, camera_comp.projection, cam_pos,
                      cursor_x, cursor_y, win_w, win_h)
    o = cam_pos.astype(np.float32)
    denom = float(np.dot(d, plane_n))
    if abs(denom) < 1e-8:
        return None
    t = float(np.dot(plane_pt - o, plane_n)) / denom
    if t <= 0:
        return None
    return (o + t * d).astype(np.float32)


def _connected_component_verts(tets_np, W, seed_verts):
    """All vertices in the connected component(s) (over ACTIVE tets, W>0) that
    contain seed_verts. Two verts are connected if an active tet shares them."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    active = tets_np[W > 0.0]
    if len(active) == 0:
        return np.unique(seed_verts).astype(np.int64)
    nv = int(tets_np.max()) + 1
    a = np.concatenate([active[:, 0], active[:, 0], active[:, 0],
                        active[:, 1], active[:, 1], active[:, 2]])
    b = np.concatenate([active[:, 1], active[:, 2], active[:, 3],
                        active[:, 2], active[:, 3], active[:, 3]])
    g = csr_matrix((np.ones(len(a)), (a, b)), shape=(nv, nv))
    _, lab = connected_components(g, directed=False)
    seed_labels = np.unique(lab[np.asarray(seed_verts, dtype=np.int64)])
    return np.where(np.isin(lab, seed_labels))[0].astype(np.int64)


def drag_begin(comp, mesh_comp, camera_comp, camera_transform,
               cursor_x, cursor_y, win_w, win_h):
    """Grab the tet under the cursor. Returns True if a drag started."""
    if comp.method is None or comp.simulator is None:
        return False
    cam_pos = np.array([camera_transform.translation.x,
                        camera_transform.translation.y,
                        camera_transform.translation.z], dtype=np.float32)
    origin, direction = _build_ray(camera_comp.view, camera_comp.projection,
                                   cam_pos, cursor_x, cursor_y, win_w, win_h)
    pos_active = comp.method.get_positions()
    n_active   = pos_active.shape[0]
    if (comp._disc_split_phys_idx is not None
            and len(comp._disc_split_phys_idx) > 0):
        render_pos = np.vstack([pos_active, pos_active[comp._disc_split_phys_idx]])
    else:
        render_pos = pos_active
    faces = _current_rendered_faces(comp)
    if faces is None or len(faces) == 0:
        return False
    face_row, t_hit = _ray_intersect_all(origin, direction, render_pos, faces)
    if face_row is None:
        return False
    hit_world  = origin + direction * t_hit
    face_verts = faces[face_row]
    phys = np.array([_phys_vert(comp, int(v), n_active) for v in face_verts],
                    dtype=np.int64)

    sim     = comp.simulator
    n_tets  = sim.n_tets
    tets_np = sim._tets.to_numpy()[:n_tets]
    parents = _find_tets_containing_vectorised(phys, tets_np)
    if not parents:
        print("[Drag] no parent tet under cursor")
        return False
    tet0      = int(parents[0])
    tet_verts = tets_np[tet0].astype(np.int64)

    mode = getattr(comp, '_drag_mode', 'elastic')
    W = sim._W.to_numpy()[:n_tets]
    if mode == 'rigid':
        ctrl_verts = _connected_component_verts(tets_np, W, tet_verts)
    else:
        # elastic: grab the clicked tet PLUS its immediate (1-ring) neighbours --
        # any ACTIVE tet sharing a vertex with it -- so the grabbed patch is
        # stiffer and translates a local chunk instead of stretching one tet.
        nbr = np.isin(tets_np, tet_verts).any(axis=1) & (W > 0.0)
        ctrl_verts = np.unique(tets_np[nbr].ravel())

    # Pin the controlled verts so the solve treats them as kinematic and our
    # per-frame position write is respected.
    #
    # NOT in 'force' mode. There the whole point is that the material gets a
    # vote: the grabbed verts stay free and are pulled by a real force, so a
    # stiff material can refuse to follow. Pinning them makes the actuator
    # infinitely strong, which tells you nothing about the material -- the
    # same reason the kinematic constraint of Section 7.4 was withdrawn.
    # Suspend the cut-vertex gate for the controlled verts, for exactly the
    # reason the orphan suspend below exists: the gate's per-step edge
    # interpolation would overwrite the drag every frame and a gated vertex
    # would look immovable (in 'force' mode it would silently ignore the pull).
    # Done BEFORE saved_fixed is read, so a gated vert is saved as the free
    # vertex it has been turned into, not as pinned.
    saved_gate = None
    _gsus = getattr(comp.method, 'gate_suspend', None)
    if callable(_gsus):
        _sg = _gsus(ctrl_verts)
        if len(_sg) > 0:
            saved_gate = _sg
            print(f"[Drag] gate suspended for {len(_sg)} gated cut verts")

    fixed = sim._fixed.to_numpy()
    saved_fixed = fixed[ctrl_verts].copy()
    if mode != 'force':
        fixed[ctrl_verts] = 1
        sim._fixed.from_numpy(fixed)

    # Suspend orphan slaving for the controlled verts (else the per-step orphan
    # kinematics overrides our drag each frame). Saved + restored on release.
    saved_orphans = None
    oid = getattr(comp.method, '_orphan_ids', None)
    if oid is not None and len(oid) > 0:
        oid = np.asarray(oid)
        keep = ~np.isin(oid, ctrl_verts)
        if not keep.all():
            saved_orphans = (comp.method._orphan_ids,
                             comp.method._orphan_masters,
                             comp.method._orphan_offsets)
            comp.method._orphan_ids     = oid[keep].astype(np.int32)
            comp.method._orphan_masters = np.asarray(comp.method._orphan_masters)[keep]
            comp.method._orphan_offsets = np.asarray(comp.method._orphan_offsets)[keep]

    # Active tets touching the grabbed verts. Watched every frame in force
    # mode so we can see the STATE the elements are in when an oscillation
    # starts, rather than only that it started. One SVD per element gives
    # both numbers that matter and neither depends on the material:
    #   det(F)   volume ratio. Toward 0 is collapsing, below 0 is inverted
    #            and the corotational model no longer means anything.
    #   |F - R|  strain magnitude, = sqrt(sum (s_i - 1)^2) from the same
    #            singular values, since |F - R| = |R(S - I)| = |S - I|.
    _touch = np.isin(tets_np, ctrl_verts).any(axis=1) & (W > 0.0)
    watch_tets = np.where(_touch)[0].astype(np.int64)

    start_pos = sim.positions.to_numpy()
    comp._drag_state = {
        'mode':          mode,
        'verts':         ctrl_verts,
        'start_pos':     start_pos[ctrl_verts].copy(),
        'plane_pt':      hit_world.astype(np.float32),
        'plane_n':       (direction / (np.linalg.norm(direction) or 1.0)).astype(np.float32),
        'grab_world':    hit_world.astype(np.float32),
        'saved_fixed':   saved_fixed,
        'saved_orphans': saved_orphans,
        'saved_gate':    saved_gate,
        # 'force' mode only: the pull is an acceleration, not a force, so it
        # is independent of vertex mass. That matters on this mesh, where
        # cut-adjacent verts can carry a mass near zero and a fixed force
        # would fling them to the clamp while the body barely moved.
        'k_accel':       float(getattr(comp, '_drag_accel', 200.0)),
        'a_max':         float(getattr(comp, '_drag_max_accel', 500.0)),
        'dt':            float(getattr(comp, 'time_step', 0.01)),
        'watch_tets':    watch_tets,
        'watch_B':       sim._B.to_numpy()[watch_tets].astype(np.float64),
        'watch_rows':    tets_np[watch_tets].astype(np.int64),
    }
    print(f"[Drag] begin ({mode}): tet {tet0}, controlling "
          f"{len(ctrl_verts)} verts. Drag to move, release to drop.")
    return True


def _report_grab_state(comp, st, sim, every=20):
    """
    MEASUREMENT. What state are the elements around the grab actually in?

    Printed every `every` frames of a force drag, so when an oscillation
    starts you can read what the material was doing at that moment instead of
    inferring it. Both quantities come from one SVD of F per element and
    neither depends on E or nu, so the same thresholds mean the same thing at
    every Poisson ratio:

        det(F)   volume ratio. 1.0 is volume preserving. Approaching 0 is a
                 collapsing element; NEGATIVE is an inverted one, at which
                 point the corotational stress is meaningless and anything
                 downstream of it is noise.
        |F - R|  strain magnitude. 0 is rigid motion. The corotational linear
                 model is a small-strain model, so large values here mean the
                 constitutive law is being used outside its range.

    If an oscillation begins while det(F) is near 1 and the strain is modest,
    the elements are in a perfectly reasonable state and the instability is
    the solver's, not the material's.
    """
    rows = st.get('watch_rows')
    if rows is None or not len(rows):
        return
    # Oscillation detection runs EVERY frame, not every `every`-th, because
    # what is being detected has a period of two frames and sampling every
    # twentieth would alias it away completely. A vertex counts as reversing
    # when its velocity turns more than 90 degrees from the previous frame
    # while both frames carry real speed. The resulting fraction is the same
    # `alternation` number tools/probe_poisson_threshold.py reports, so an
    # interactive run and a headless one can be compared directly.
    #
    # It watches the whole grabbed REGION, not the grabbed vertices. In force
    # mode the grabbed vertices are driven by the drag spring, so their
    # velocity follows the cursor and rarely reverses, while the twitching is
    # in the material around them. Watching only the grabbed set reported
    # osc = 0% on a run carrying 61 inverted elements, which is how this was
    # caught.
    if '_watch_verts' not in st:
        st['_watch_verts'] = np.unique(np.asarray(rows).reshape(-1))
        # The neighbourhood MINUS the grabbed vertices. The drag writes
        # velocity only into the grabbed ones, so this subset can only gain
        # energy through the simulation itself. If its kinetic energy climbs
        # while the actuator is doing nothing, the step is creating energy,
        # which an implicit integrator is not supposed to do. That is the
        # measurement the loop needs: the chain force -> solve -> velocity ->
        # position -> force closes on itself, so the question stopped being
        # "what moves F" and became "which arrow adds energy".
        st['_free_verts'] = np.setdiff1d(st['_watch_verts'],
                                         np.asarray(st['verts']))
        st['_m_free'] = (sim._masses.to_numpy()[st['_free_verts']]
                         .astype(np.float64))
    try:
        _vf = sim.velocities.to_numpy()[st['_free_verts']].astype(np.float64)
        _ke = 0.5 * float((st['_m_free'] * (_vf ** 2).sum(axis=1)).sum())
        st['_ke_now'] = _ke
        if '_ke_win0' not in st:
            st['_ke_win0'] = _ke
        st['_ke_max'] = max(st.get('_ke_max', 0.0), _ke)

        _v = sim.velocities.to_numpy()[st['_watch_verts']].astype(np.float64)
        _vp = st.get('_v_prev')
        if _vp is not None and _vp.shape == _v.shape:
            _m = np.linalg.norm(_v, axis=1) * np.linalg.norm(_vp, axis=1)
            _live = _m > 1e-4
            _rev = (np.einsum('ij,ij->i', _v, _vp) < 0.0) & _live
            st['_alt_hits'] = st.get('_alt_hits', 0) + int(_rev.sum())
            st['_alt_n'] = st.get('_alt_n', 0) + int(_live.sum())
        st['_v_prev'] = _v
    except Exception:
        pass

    st['_probe_n'] = st.get('_probe_n', 0) + 1
    if st['_probe_n'] % every:
        return
    try:
        alt = (st.get('_alt_hits', 0) / st['_alt_n']) if st.get('_alt_n') else 0.0
        st['_alt_hits'] = st['_alt_n'] = 0
        # Remember the worst window of the whole drag, so a short burst is
        # still reported at release even if it fell between two reports or
        # scrolled away. A grab that oscillates for twenty frames and then
        # settles would otherwise leave no trace.
        if alt > st.get('_alt_peak', 0.0):
            st['_alt_peak'] = alt
            st['_alt_peak_at'] = st['_probe_n']

        P = sim.positions.to_numpy().astype(np.float64)
        x = P[rows]                                   # (M,4,3)
        Ds = np.stack([x[:, 0] - x[:, 3],
                       x[:, 1] - x[:, 3],
                       x[:, 2] - x[:, 3]], axis=2)    # (M,3,3)
        F = Ds @ st['watch_B']
        s = np.linalg.svd(F, compute_uv=False)        # (M,3)
        det = np.linalg.det(F)
        strain = np.sqrt(((s - 1.0) ** 2).sum(axis=1))
        n_inv = int((det <= 0.0).sum())
        print("[GrabState] tets=%d  det(F) min=%.4f max=%.4f  inverted=%d  "
              "|F-R| max=%.4f mean=%.4f  osc=%.0f%%"
              % (len(rows), float(det.min()), float(det.max()), n_inv,
                 float(strain.max()), float(strain.mean()), 100.0 * alt),
              flush=True)

        # The energy balance over this window. KE is of the undriven
        # neighbourhood only; drag work is what the actuator put into the
        # grabbed vertices. Energy created inside the step shows up as KE
        # rising while drag work stays near zero.
        _k0 = st.get('_ke_win0', 0.0)
        _k1 = st.get('_ke_now', 0.0)
        _wk = st.get('_drag_work', 0.0)
        _verdict = ''
        if _k1 - _k0 > max(1e-9, 0.05 * abs(_k0)) and abs(_wk) < 0.2 * (_k1 - _k0):
            _verdict = '   <-- KE rising, actuator is not supplying it'
        print("            energy: KE(free) %.5g -> %.5g (peak %.5g), "
              "drag work %.5g%s"
              % (_k0, _k1, st.get('_ke_max', 0.0), _wk, _verdict), flush=True)
        st['_ke_win0'] = _k1
        st['_ke_max'] = _k1
        st['_drag_work'] = 0.0
        # 0.10 rather than 0.25: the headless sweep put a CLEAN run at 0.0 to
        # 0.1 per cent and the first visibly bad ratio at 9.5 per cent, so a
        # quarter was set well above the level that already matters.
        if alt > 0.10:
            _osc_anatomy(sim, st, rows, F, det)
    except Exception as _e:
        print("[GrabState] skipped (%s)" % _e, flush=True)


def _osc_anatomy(sim, st, rows, F, det):
    """MEASUREMENT. Why is the force reversing, this time?

    Printed only on a report where the grabbed region is actually
    alternating, so it stays quiet until the bug is live. It is the same
    backward walk tools/probe_force_origin.py does, from the nodal force to
    whichever input is flipping its sign:

        shear / vol   the two halves of the stress, so the dominant one shows
        tr(S)-3       the scalar the volumetric term is proportional to. If
                      THIS alternates, the element is genuinely swinging
                      between compressed and expanded.
        |dR|          how far the rotation moved since the previous report.
                      2.83 is 2*sqrt(2), exactly a 180 degree flip, which
                      means the rotation jumped rather than turned and the
                      force reversal came out of a near-flat element where
                      the rotation is barely determined.
        s_min         the smallest singular value, which is what the Irving
                      clamp holds away from zero. Near zero here with the
                      clamp on would mean the clamp is set too low.
    """
    try:
        mu = float(sim._mu)
        lam = float(getattr(sim, '_la_eff', 0.0))
        clamp = float(getattr(sim, '_sv_clamp', 0.0))
        U, sv, Vt = np.linalg.svd(F)
        # Taichi's convention: a proper rotation always, sign carried in the
        # smallest singular value. Verified in tools/probe_polar_inverted.py.
        flip = np.linalg.det(U @ Vt) < 0
        if flip.any():
            k = np.argmin(sv, axis=1)
            idx = np.flatnonzero(flip)
            U[idx, :, k[idx]] *= -1
            sv[idx, k[idx]] *= -1
        R = U @ Vt
        svc = np.maximum(sv, clamp) if clamp > 0.0 else sv
        trS = svc.sum(axis=1)
        Fc = U @ (svc[:, :, None] * Vt) if clamp > 0.0 else F

        W = sim._W.to_numpy()[st['watch_tets']].astype(np.float64)
        B = st['watch_B']
        P_sh = 2.0 * mu * (Fc - R)
        P_vo = lam * (trS - 3.0)[:, None, None] * R
        H_sh = -W[:, None, None] * P_sh @ B.transpose(0, 2, 1)
        H_vo = -W[:, None, None] * P_vo @ B.transpose(0, 2, 1)
        mag_sh = np.linalg.norm(H_sh, axis=(1, 2))
        mag_vo = np.linalg.norm(H_vo, axis=(1, 2))
        w = int(np.argmax(mag_sh + mag_vo))

        prev = st.get('_R_prev_w')
        dR = (float(np.linalg.norm(R[w] - prev, 'fro'))
              if prev is not None and st.get('_w_prev') == w else float('nan'))
        st['_R_prev_w'], st['_w_prev'] = R[w].copy(), w

        print("            worst tet %d  |shear|=%.4g |vol|=%.4g  "
              "tr(S)-3=%+.4f  s_min=%+.4f  det=%+.4f  |dR|=%.4f%s"
              % (int(st['watch_tets'][w]), mag_sh[w], mag_vo[w],
                 trS[w] - 3.0, float(sv[w].min()), float(det[w]), dR,
                 '  <-- 180 deg rotation flip' if dR > 2.5 else ''),
              flush=True)
    except Exception as _e:
        print("            anatomy skipped (%s)" % _e, flush=True)


def drag_update(comp, camera_comp, camera_transform,
                cursor_x, cursor_y, win_w, win_h):
    """Move the controlled verts to follow the cursor on the drag plane."""
    st = getattr(comp, '_drag_state', None)
    if st is None:
        return
    cam_pos = np.array([camera_transform.translation.x,
                        camera_transform.translation.y,
                        camera_transform.translation.z], dtype=np.float32)
    target = _project_cursor_to_plane(camera_comp, cam_pos, cursor_x, cursor_y,
                                      win_w, win_h, st['plane_pt'], st['plane_n'])
    if target is None:
        return
    offset = (target - st['grab_world']).astype(np.float32)
    sim = comp.simulator
    verts = st['verts']
    goal = (st['start_pos'] + offset).astype(np.float32)

    if st['mode'] == 'force':
        # Pull the grabbed verts toward the cursor with a damped spring,
        # expressed as an acceleration so it does not depend on vertex mass,
        # and applied as a velocity change BEFORE the step so the implicit
        # solve carries it as v_old. The material can resist it.
        #
        # Damping is critical for a unit-mass oscillator, c = 2 sqrt(k), so
        # the grab settles on the cursor instead of ringing around it and
        # there is only one knob to tune.
        #
        # The pull is CAPPED. Without a cap this is a spring whose extension
        # is the distance the cursor has run ahead of a vertex that cannot
        # follow, so against a stiff material it grows without bound and
        # eventually overpowers anything -- which is the pinned actuator's
        # problem wearing a different hat, just delayed by however long it
        # takes to drag that far. A real probe has a maximum grip. Only the
        # spring part is capped; damping is left alone because it only ever
        # removes energy.
        k = st['k_accel']
        c = 2.0 * np.sqrt(k)
        a_max = st['a_max']
        pos = sim.positions.to_numpy()[verts]
        vel = sim.velocities.to_numpy()

        spring = k * (goal - pos)
        mag = np.linalg.norm(spring, axis=1)
        over = mag > a_max
        if over.any():
            spring[over] *= (a_max / mag[over])[:, None]
        # Energy the ACTUATOR puts in this frame, measured rather than
        # assumed: the kinetic energy of the grabbed vertices across the
        # injection. Needed because the oscillation was observed continuing
        # while the drag was doing essentially nothing, and "essentially
        # nothing" has to be a number before it can carry an argument.
        if '_m_grab' not in st:
            st['_m_grab'] = sim._masses.to_numpy()[verts].astype(np.float64)
        _mg = st['_m_grab']
        _ke0 = 0.5 * float((_mg * (vel[verts].astype(np.float64) ** 2)
                            .sum(axis=1)).sum())
        accel = spring - c * vel[verts]
        vel[verts] += accel * st['dt']
        sim.velocities.from_numpy(vel)
        _ke1 = 0.5 * float((_mg * (vel[verts].astype(np.float64) ** 2)
                            .sum(axis=1)).sum())
        st['_drag_work'] = st.get('_drag_work', 0.0) + (_ke1 - _ke0)

        st['peak_lag'] = max(st.get('peak_lag', 0.0),
                             float(np.abs(goal - pos).max()))
        st['peak_pull'] = max(st.get('peak_pull', 0.0), float(mag.max()))
        st['frames_capped'] = st.get('frames_capped', 0) + int(bool(over.any()))
        st['frames'] = st.get('frames', 0) + 1
        _report_grab_state(comp, st, sim)
        return

    # elastic / rigid: kinematic. The verts are pinned, so writing position
    # directly IS the actuation, and the material has no say.
    pos = sim.positions.to_numpy()
    pos[verts] = goal
    sim.positions.from_numpy(pos)
    vel = sim.velocities.to_numpy()
    vel[verts] = 0.0
    sim.velocities.from_numpy(vel)


def drag_end(comp):
    """Restore pinned/orphan state; leave the island where it was dragged."""
    st = getattr(comp, '_drag_state', None)
    if st is None:
        return
    if st.get('mode') == 'force' and st.get('frames'):
        # What the actuator actually managed, so a run reports a number
        # rather than an impression. `lag` is how far the cursor got ahead of
        # the grabbed verts: small means the material followed, large means
        # it refused. `capped` is the fraction of frames the pull was at its
        # ceiling, so a run that oscillated while never reaching the cap was
        # not out-pulled and the cause is elsewhere.
        print("[Drag] force mode: peak pull %.1f of %.1f max (%.0f%% of "
              "frames capped), peak cursor lag %.4f"
              % (st.get('peak_pull', 0.0), st['a_max'],
                 100.0 * st.get('frames_capped', 0) / st['frames'],
                 st.get('peak_lag', 0.0)), flush=True)
        # The whole drag in one line, so a burst that fell between two
        # periodic reports is still on the record.
        print("[Drag] worst oscillation this grab: osc=%.0f%% (report %d of "
              "%d)%s"
              % (100.0 * st.get('_alt_peak', 0.0),
                 st.get('_alt_peak_at', 0), st.get('_probe_n', 0),
                 '' if st.get('_alt_peak', 0.0) > 0.10
                 else '   <-- never oscillated'), flush=True)
        # Whether the substep trigger actually fired, stated rather than
        # inferred from behaviour. The first version of this trigger never
        # fired at all and the only clue was that nothing changed.
        _s = comp.simulator
        if getattr(_s, '_adaptive_substeps', 0):
            _n = getattr(_s, 'substep_frames', 0)
            print("[Drag] substeps: fired on %d frames, %d extra solves, "
                  "peak flip-flop count %d (threshold %d)%s"
                  % (_n, getattr(_s, 'substep_total', 0),
                     getattr(_s, 'osc_peak', 0), _s._osc_threshold,
                     '   <-- NEVER FIRED' if _n == 0 else ''), flush=True)
            _s.substep_frames = 0
            _s.substep_total = 0
            _s.osc_peak = 0
    sim = comp.simulator
    fixed = sim._fixed.to_numpy()
    fixed[st['verts']] = st['saved_fixed']
    sim._fixed.from_numpy(fixed)
    vel = sim.velocities.to_numpy()
    vel[st['verts']] = 0.0
    sim.velocities.from_numpy(vel)
    if st['saved_orphans'] is not None:
        (comp.method._orphan_ids,
         comp.method._orphan_masters,
         comp.method._orphan_offsets) = st['saved_orphans']
    # Resume the gate AFTER the saved_fixed restore above, never before. A vert
    # whose last parent was born during the drag was saved as fixed=1 and has
    # just been re-pinned by that restore; gate_resume is what notices it is no
    # longer gated and frees it. Verts still gated snap back to their edge
    # interpolation, which is the same thing the orphan restore does.
    if st.get('saved_gate') is not None:
        _gres = getattr(comp.method, 'gate_resume', None)
        if callable(_gres):
            _gres(st['saved_gate'])
    comp._drag_state = None
    print(f"[Drag] released ({st['mode']}): {len(st['verts'])} verts dropped.")
