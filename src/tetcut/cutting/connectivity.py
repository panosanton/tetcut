"""
Under-attached component detection for a live tetrahedral mesh.

WHAT THIS IS FOR
----------------
Sliver culling is a LOCAL decision made on element volume. It has a GLOBAL
consequence nothing was checking: it can leave a connected group of live
elements joined to the rest of the mesh through only one or two vertices.

Corotational FEM has exactly zero stiffness against a rigid rotation. A group
attached at a single vertex is therefore free to spin about that vertex at no
energy cost and has three exact rotational zero modes; a group attached along
one edge has one, rotation about that edge. Nothing restores them. Only the
global damping term removes the motion, so any disturbance -- the opening
impulse, a drag, a neighbouring element being born -- sets the group swinging,
and it decays slowly and visibly, carrying its drawn faces out of the surface.

Measured instance (bunny, seed 5), the cluster around INTER vertex 44080:

    group of 5 verts (34437, 43435, 44080, 44247, 44248)
    3 softest stiffnesses = 1.0042e-04 2.0664e-04 3.9756e-04
    stiffest              = 1.5052e+04         -> ratio 6.7e-09, float32 noise
    softest mode is 100% a rigid rotation, |w|/|t| = 32
    pivot amplitude (vert 34437) = 0.000 exactly

Three near-zero modes is the signature: it is the number of rotational degrees
of freedom of a rigid body pinned at one point.

WHY THE EXISTING CHECKS MISS IT
-------------------------------
The orphan detector catches the zero-dimensional version, a vertex left with
no live element at all, and kinematically slaves it. The `min_active_tets`
hinge fix counts live elements at a vertex. Both are counts, and a count
cannot see connectivity: vertex 44080 owns two live elements and is still free
to rotate, because those two elements are the whole island.

NAMES FOR IT IN THE LITERATURE
------------------------------
In CutFEM this is the small cut problem; the two standard remedies are ghost
penalty (weak: a stabilisation term letting a poorly supported region borrow
stability from a well supported neighbour) and cell agglomeration (strong:
merge the badly cut cell into a neighbour). Burman and co-authors argue
agglomeration handles small cut cells and topological changes together,
independent of discretization, which is this situation. In meshing, a vertex
whose incident elements form more than one face-connected fan is a singular or
non-manifold vertex, and fan counting is the standard test; that is
`_fan_components` below. In structural FEA the consequence is a rank
deficiency, found by eigen-analysis of the stiffness -- which is what the pick
inspector's patch-mode report does for one cluster. This module is the global
version of that report.

ALGORITHM
---------
A local fan test is necessary but not sufficient, because two fans meeting at
a vertex may be joined elsewhere in the mesh. So it runs in two stages.

1. CHEAP GLOBAL FILTER. Build every face of every live element, keep those
   shared by exactly two elements, and from each pair emit three "fan edges",
   one per vertex of the shared face, joining the two elements' corners at that
   vertex. Connected components of that corner graph are the fans. A vertex
   whose corners fall into more than one component is a candidate. One scipy
   call, no Python loop over vertices.

2. EXACT CHECK PER CANDIDATE. Breadth-first search the live mesh from the
   smallest fan, crossing between elements that share any vertex except the
   excluded ones. If it exhausts without reaching another fan, the group is a
   genuine island. If it escapes, the vertex it escaped through is recorded and
   the search is retried excluding that vertex too, which is how an
   edge-attached group (one zero mode) is found. Searches are capped: a group
   that grows past the cap is the main body and there is nothing to learn by
   walking the rest of it.
"""

from __future__ import annotations

import numpy as np


def _fan_components(tets: np.ndarray, live: np.ndarray):
    """
    Split each vertex's incident live elements into face-connected fans.

    Returns (corner_label, corner_slot_local, corner_vert) where corner
    i = 4*e + k refers to vertex `corner_vert[i]` of live element e, and two
    corners share a label exactly when their elements are joined by a chain of
    live elements meeting face to face at that same vertex.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    slots = np.where(live)[0]
    L = len(slots)
    if L == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z
    T = tets[slots]

    corner_slot = np.repeat(np.arange(L, dtype=np.int64), 4)
    corner_vert = T.ravel().astype(np.int64)

    FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
                     dtype=np.int64)
    key = np.sort(T[:, FACES].reshape(-1, 3), axis=1)
    owner = np.repeat(np.arange(L, dtype=np.int64), 4)

    order = np.lexsort((key[:, 2], key[:, 1], key[:, 0]))
    key_s, owner_s = key[order], owner[order]
    same = np.all(key_s[:-1] == key_s[1:], axis=1)
    pi = np.where(same)[0]
    n_corner = 4 * L
    if len(pi) == 0:
        return np.arange(n_corner, dtype=np.int64), corner_slot, corner_vert

    a_slot, b_slot = owner_s[pi], owner_s[pi + 1]
    shared = key_s[pi]                      # the 3 vertices of the shared face

    # Join the two elements' corners AT each shared vertex. Local positions
    # differ between the two elements, so match on vertex id, not position.
    src, dst = [], []
    for t in range(3):
        v = shared[:, t]
        ca = np.argmax(T[a_slot] == v[:, None], axis=1)
        cb = np.argmax(T[b_slot] == v[:, None], axis=1)
        src.append(4 * a_slot + ca)
        dst.append(4 * b_slot + cb)
    src = np.concatenate(src)
    dst = np.concatenate(dst)

    g = coo_matrix((np.ones(len(src), dtype=np.int8), (src, dst)),
                   shape=(n_corner, n_corner))
    _, lab = connected_components(g, directed=False)
    return lab.astype(np.int64), corner_slot, corner_vert


def _grow(seed, other_fan, excluded, T, incident, cap):
    """
    Breadth-first over live elements from `seed`, crossing between elements
    that share any vertex NOT in `excluded`.

    Returns (group, escape_vert, hit) where `hit` True means the search reached
    the pivot's other fan or exceeded `cap`, so this is not an island, and
    `escape_vert` is the vertex it first crossed on a hit -- the candidate for
    a second exclusion, which is how edge attachment is detected.
    """
    grp = set(int(e) for e in seed)
    frontier = list(grp)
    while frontier:
        if len(grp) > cap:
            return None, None, True
        e = frontier.pop()
        for u in T[e]:
            u = int(u)
            if u in excluded:
                continue
            for nb in incident(u):
                nb = int(nb)
                if nb in grp:
                    continue
                if nb in other_fan:
                    return None, u, True
                grp.add(nb)
                frontier.append(nb)
    return grp, None, False


def _attachment(grp, T, incident):
    """Vertices of `grp` that are also used by elements outside it."""
    arr = np.fromiter(grp, dtype=np.int64, count=len(grp))
    att = set()
    for u in np.unique(T[arr].ravel()):
        u = int(u)
        if any(int(nb) not in grp for nb in incident(u)):
            att.add(u)
    return att


def find_underattached_components(tets: np.ndarray,
                                  live: np.ndarray,
                                  n_verts: int,
                                  max_island_tets: int = 2000,
                                  verbose: bool = True):
    """
    Find connected groups of live elements joined to the rest of the mesh
    through fewer than three vertices.

    tets    : (S, 4) int, the full slot array (superset rows included)
    live    : (S,)  bool, slots that are active and non-sliver
    n_verts : vertex count of the index space `tets` refers to

    Returns a list of dicts, each
        {'slots': slot ids, 'verts': vertex ids,
         'attach': attachment vertices, 'zero_modes': 3 point / 1 edge}
    """
    tets = np.asarray(tets)
    live = np.asarray(live, dtype=bool)
    slots = np.where(live)[0]
    if len(slots) == 0:
        return []
    T = tets[slots]
    L = len(slots)

    lab, corner_slot, corner_vert = _fan_components(tets, live)

    order = np.lexsort((lab, corner_vert))
    cv, cl = corner_vert[order], lab[order]
    fan_start = np.r_[True, (cv[1:] != cv[:-1]) | (cl[1:] != cl[:-1])]
    nfans = np.bincount(cv[fan_start], minlength=n_verts)
    cand = np.where(nfans > 1)[0]
    if verbose:
        print(f"[Islands] {L:,} live elements, "
              f"{int((nfans > 0).sum()):,} live verts, "
              f"{len(cand):,} vertices whose elements form more than one fan",
              flush=True)
    if len(cand) == 0:
        return []

    vflat = T.ravel().astype(np.int64)
    eflat = np.repeat(np.arange(L, dtype=np.int64), 4)
    vorder = np.argsort(vflat, kind='stable')
    vsorted, esorted = vflat[vorder], eflat[vorder]
    vstart = np.searchsorted(vsorted, np.arange(n_verts + 1))

    def incident(v):
        return esorted[vstart[v]:vstart[v + 1]]

    corner_key = corner_slot * np.int64(n_verts) + corner_vert
    korder = np.argsort(corner_key, kind='stable')
    ck, lab_k = corner_key[korder], lab[korder]

    def fan_of(elem, v):
        k = elem * np.int64(n_verts) + v
        i = np.searchsorted(ck, k)
        return int(lab_k[i]) if i < len(ck) and ck[i] == k else -1

    found, seen = [], set()
    for v in cand:
        inc = incident(v)
        if len(inc) == 0:
            continue
        fans = np.array([fan_of(int(e), int(v)) for e in inc])
        uniq = np.unique(fans)
        if len(uniq) < 2:
            continue
        sizes = sorted((int((fans == f).sum()), int(f)) for f in uniq)
        for _, f in sizes[:-1]:                 # never test the largest fan
            seed = inc[fans == f]
            other = set(int(e) for e in inc[fans != f])
            grp, esc, hit = _grow(seed, other, {int(v)}, T, incident,
                                  max_island_tets)
            if hit and esc is not None:
                # Escaped through one other vertex: retry excluding it too.
                # If it now stays local the group is EDGE-attached, which is
                # one rotational zero mode rather than three.
                grp, _, hit = _grow(seed, other, {int(v), int(esc)}, T,
                                    incident, max_island_tets)
            if hit or grp is None:
                continue
            gslots = slots[np.fromiter(grp, dtype=np.int64, count=len(grp))]
            keyg = (len(gslots), int(gslots.min()), int(gslots.max()))
            if keyg in seen:
                continue
            seen.add(keyg)
            att = _attachment(grp, T, incident) | {int(v)}
            arr = np.fromiter(grp, dtype=np.int64, count=len(grp))
            found.append({
                'slots': gslots,
                'verts': np.unique(T[arr].ravel()),
                'attach': np.asarray(sorted(att), dtype=np.int64),
                'zero_modes': 3 if len(att) == 1 else (1 if len(att) == 2
                                                       else 0),
            })
    return found
