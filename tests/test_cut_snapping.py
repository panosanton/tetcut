"""What crossing-to-vertex snapping does to the cut topology.

A plane that clips a corner off a tetrahedron inserts intersection vertices a
hair away from one that already exists, and the sub-tets built on them are
needles. The volume cull cannot remove them: a needle has MORE volume than a
regular tet of the same edge length, not less, so a volume threshold is the
wrong instrument. `_needle_normal_fix` does not remove them either; it only
drops faces with an aspect ratio over 10 from normal accumulation, so a needle
stops spoiling the shading and stays in the mesh and in the solve.

`snap_tol` stops them being created: a crossing whose nearer endpoint lies
within that distance of the cut plane reuses the endpoint instead of inserting
a vertex.

Four properties have to hold, and all four have bitten:

1. THE TEST IS A DISTANCE TO THE PLANE. It used to be a fraction of the edge
   parameter. Both Steinemann et al. and Nienhuys compare the vertex's
   distance to the cutting surface, and the difference is not cosmetic: a long
   edge lying nearly parallel to the plane passes a fractional test while its
   endpoint sits far off the plane, which is the largest displacement the snap
   can produce and so the worst case, not the best.

2. A SURFACE VERTEX IS NEVER SNAPPED. The gate used to be on the EDGE, holding
   back any edge of a boundary face. That is not the same set as the edges that
   can reach a surface vertex: a chord through the interior joining two surface
   vertices belongs to no boundary face, so it snapped, and its target was a
   surface vertex. On the bunny that accounted for 37 of 109 snap targets. The
   outside of the model is where the cut meets the air, and that detail, slivers
   included, is wanted exactly as the plane cuts it.

3. THE SURVIVORS STILL TILE THE PARENT. A snap collapses an edge of the
   subdivision template, so sub-tets naming the same vertex twice are dropped.
   If the remaining rows did not fill the parent, that would be a hole in the
   mesh rather than a cleanup, and volume is what says which it is.

4. side_label AGREES WITH THE TETS. The label is what orphan master picking
   reads to decide a vertex's half. It was assigned from the sign of the
   signed distance, which is sound only while no original vertex is shared
   between the halves. Snapping breaks that invariant, and breaks it for
   exactly the vertices whose sign means least, since a crossing snaps because
   its nearer endpoint is a hair from the plane. Left unfixed, an above row
   holds a vertex labelled below, master picking gives it a below master and
   drives it across the plane: above vertices stuck on the below half.
"""
import numpy as np
import pytest

from tetcut.cutting.cut_utils import _split_crossed_tets
from tetcut.cutting import cut_utils as cu


# --------------------------------------------------------------------------
# One tet, one corner clipped
# --------------------------------------------------------------------------
#
# Every vertex of a lone tetrahedron is on its boundary, so these cases pass
# surface_verts=None to exercise the distance test on its own. The gate gets
# its own test below, and the mesh with a genuine interior vertex is further
# down.

UNIT_POS = np.array([[0.0, 0.0, 0.0],
                     [1.0, 0.0, 0.0],
                     [0.0, 1.0, 0.0],
                     [0.0, 0.0, 1.0]], dtype=np.float32)
UNIT_TET = np.array([[0, 1, 2, 3]], dtype=np.int32)
EPS = 0.001


def _tet_volume(p):
    return abs(float(np.dot(np.cross(p[1] - p[0], p[2] - p[0]),
                            p[3] - p[0]))) / 6.0


def _split(dist, snap_dist, surface_verts):
    return _split_crossed_tets(UNIT_TET, UNIT_POS,
                               np.asarray(dist, dtype=np.float32),
                               surface_tet_indices=None, split_mask=None,
                               snap_dist=snap_dist,
                               surface_verts=surface_verts)


def test_corner_clip_becomes_the_whole_tet():
    """v0 a hair above the plane: snapping must absorb the clip entirely."""
    dist = [+EPS, -1.0, -1.0, -1.0]
    pos, above, below, inter = _split(dist, 0.1, None)[:4]

    assert len(inter) == 0, "snapping should insert no intersection vertex"
    assert len(pos) == 4, "snapping should add no positions"
    assert len(above) == 0, "the above sliver should collapse away"
    assert len(below) == 1
    assert sorted(below[0].tolist()) == [0, 1, 2, 3], \
        "the clip should leave exactly the original tet, below"


def test_without_snapping_the_needles_are_created():
    """The case the snap exists for, so the test above is not vacuous."""
    dist = [+EPS, -1.0, -1.0, -1.0]
    pos, above, below, inter = _split(dist, 0.0, None)[:4]

    assert len(inter) == 3
    assert len(above) == 1 and len(below) == 3
    for nid, _vi, _vj, _t in inter:
        d = float(np.linalg.norm(pos[nid] - UNIT_POS[0]))
        assert d < 2.0 * EPS, \
            "the inserted vertex sits on top of v0, which is the needle"


def test_surface_vertices_are_held_back():
    """Identical to snapping off when every candidate is a surface vertex."""
    dist = [+EPS, -1.0, -1.0, -1.0]
    all_surface = np.ones(4, dtype=bool)
    off = _split(dist, 0.0, None)[:4]
    on = _split(dist, 0.1, all_surface)[:4]

    assert len(on[3]) == len(off[3]), "a surface vertex must not be snapped"
    assert len(on[1]) == len(off[1])
    assert len(on[2]) == len(off[2])


def test_the_threshold_is_a_distance_not_an_edge_fraction():
    """The fractional test snapped a vertex that is far off the plane.

    v0 sits 0.05 from the plane and the opposite ends 1.0 away, so the
    crossing lands at t = 0.0476 of the way along: inside a fractional
    tolerance of 0.1, and the old test snapped it, displacing the cut surface
    by the full 0.05. A distance test with the same intent refuses it.
    """
    dist = [+0.05, -1.0, -1.0, -1.0]
    t = 0.05 / 1.05
    assert t < 0.1, "the old fractional test would have snapped this"

    # Distance test, tolerance well under the 0.05 standoff: no snap.
    far = _split(dist, 0.01, None)[:4]
    assert len(far[3]) == 3, \
        "a vertex 0.05 from the plane is not within 0.01 of it"

    # Same edge, same t, tolerance above the standoff: snaps.
    near = _split(dist, 0.1, None)[:4]
    assert len(near[3]) == 0


@pytest.mark.parametrize('dist', [
    [+EPS, -1.0, -1.0, -1.0],      # 1+3, v0 just above
    [-EPS, +1.0, +1.0, +1.0],      # 3+1, v0 just below
    [+EPS, +1.0, -1.0, -1.0],      # 2+2, v0 just above
    [+1.0, +EPS, -1.0, -1.0],      # 2+2, v1 just above
    [+1.0, +1.0, -EPS, -1.0],      # 2+2, v2 just below
    [-1.0, -1.0, -1.0, +EPS],      # 1+3, v3 just above
])
def test_snapping_still_tiles_the_parent(dist):
    """Dropping the collapsed rows must not leave a hole."""
    parent = _tet_volume(UNIT_POS.astype(np.float64))
    pos, above, below = _split(dist, 0.1, None)[:3]
    P = np.asarray(pos, dtype=np.float64)
    total = sum(_tet_volume(P[np.asarray(r, dtype=np.int64)])
                for r in list(above) + list(below))
    assert total == pytest.approx(parent, abs=1e-9)


# --------------------------------------------------------------------------
# side_label, on a mesh that has a genuine interior vertex
# --------------------------------------------------------------------------
#
# Neither a two-tet mesh nor a cube cut into six tets can test this, and the
# cube is the instructive failure: it has an interior EDGE, its main diagonal,
# which is what an earlier version of this file relied on, but all eight of its
# vertices are on the boundary. Under a gate keyed on the vertex rather than
# the edge, nothing in it can snap at all.
#
# Coning the triangulated cube surface to a centre vertex gives 12 tets over 9
# vertices, of which vertex 8, the centre, is the only interior one. A plane a
# hair below the centre snaps the four crossed centre-to-top edges onto it,
# while the eight crossed corner-to-corner edges are held back because both
# their endpoints are on the surface.

_CUBE_CORNERS = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                 [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]
CONE_POS = np.array(_CUBE_CORNERS + [[0.5, 0.5, 0.5]], dtype=np.float32)
CENTRE = 8

# The twelve boundary triangles, two per cube face, each coned to the centre.
_SURF_TRIS = [(0, 1, 3), (0, 3, 2),      # z = 0
              (4, 5, 7), (4, 7, 6),      # z = 1
              (0, 1, 5), (0, 5, 4),      # y = 0
              (2, 3, 7), (2, 7, 6),      # y = 1
              (0, 2, 6), (0, 6, 4),      # x = 0
              (1, 3, 7), (1, 7, 5)]      # x = 1
CONE_TETS = np.array([[a, b, c, CENTRE] for a, b, c in _SURF_TRIS],
                     dtype=np.int32)

CONE_NRM = np.array([0.0, 0.0, 1.0], dtype=np.float32)
CONE_EPS = 0.004
CONE_ORIGIN = np.array([0.0, 0.0, 0.5 + CONE_EPS], dtype=np.float32)


def _cut_cone(snap_tol, snap_move=True):
    n = len(CONE_POS)
    return cu._cut_topology_physics(
        CONE_TETS, CONE_POS.copy(), np.zeros_like(CONE_POS),
        np.ones(n, dtype=np.float32), np.zeros(n, dtype=np.int32), 0.0,
        np.zeros(3, dtype=np.float32), CONE_ORIGIN, CONE_NRM,
        build_simulator=False, snap_tol=snap_tol, snap_move=snap_move)


def _mesh_volume(res):
    P = np.asarray(res[1], dtype=np.float64)
    rows = np.asarray(res[5], dtype=np.int64)
    a, b, c, d = P[rows[:, 0]], P[rows[:, 1]], P[rows[:, 2]], P[rows[:, 3]]
    return float(np.abs(np.einsum('ij,ij->i',
                                  np.cross(b - a, c - a), d - a)).sum()) / 6.0


def test_snap_fires_on_the_interior_centre_vertex():
    """Without this the label test below would prove nothing."""
    off = _cut_cone(0.0)
    on = _cut_cone(0.2)
    n_off, n_on = len(off[10]), len(on[10])

    assert n_off == 12, (
        "expected 4 centre-to-top plus 8 corner-to-corner crossings, got %d"
        % n_off)
    assert n_on == 8, (
        "the 4 centre edges should snap and the 8 surface-to-surface edges "
        "should not, leaving 8 crossings; got %d" % n_on)


def test_surface_vertices_are_not_snapped_on_the_cone():
    """The silhouette must be untouched: no corner may become a snap target.

    Each of the eight corner-to-corner crossings has one endpoint 0.496 from
    the plane and one 0.504, so none is within the tolerance anyway. The case
    that mattered on the bunny is the centre edge, whose far endpoint IS a
    corner; it must snap onto the centre and never onto the corner.
    """
    on = _cut_cone(0.2)
    all_tets, n_split = np.asarray(on[5]), int(on[7])

    used = np.unique(all_tets)
    orig_used = used[used < len(CONE_POS)]
    for v in orig_used:
        if int(v) == CENTRE:
            continue
        rows = [r.tolist() for r in all_tets if int(v) in r.tolist()]
        assert rows, "corner %d fell out of the mesh" % int(v)

    # A held-back crossing inserts a real vertex, which lands ON the plane.
    for nid, _vi, _vj, _t in on[10]:
        z = float(np.asarray(on[1])[nid][2])
        assert z == pytest.approx(0.5 + CONE_EPS, abs=1e-5), \
            "an inserted vertex must sit exactly on the cut plane"
    assert n_split == len(CONE_POS) + len(on[10])


def test_the_move_puts_the_snapped_vertex_on_the_plane():
    """The second half of the algorithm, and the reason it exists.

    Reusing the endpoint in place leaves it off the plane by its own distance,
    so the wound surface is not planar and its faces tilt. With the move, every
    vertex the wound is built from lies on the plane and the surface is flat.
    """
    off = _cut_cone(0.2, snap_move=False)
    on = _cut_cone(0.2, snap_move=True)

    d_off = float(np.dot(np.asarray(off[1])[CENTRE] - CONE_ORIGIN, CONE_NRM))
    d_on = float(np.dot(np.asarray(on[1])[CENTRE] - CONE_ORIGIN, CONE_NRM))

    assert abs(d_off) == pytest.approx(CONE_EPS, abs=1e-6), \
        "without the move the snapped vertex keeps its own standoff"
    assert abs(d_on) < 1e-6, "the move must put it exactly on the plane"

    # The duplicate carries the moved position too, or the two halves of the
    # wound would not meet.
    shared = list(off[8])
    assert CENTRE in shared, "the snapped centre should be seam-duplicated"
    dup = int(on[7]) + shared.index(CENTRE)
    d_dup = float(np.dot(np.asarray(on[1])[dup] - CONE_ORIGIN, CONE_NRM))
    assert abs(d_dup) < 1e-6, "the below-half copy must be on the plane too"


def test_the_move_conserves_total_volume():
    """It can only do this because every moved vertex is interior.

    Moving an interior vertex re-triangulates the inside of its one-ring
    without touching that ring's boundary, so the union of its elements, and
    therefore the mesh, keeps its volume exactly. A surface vertex has no such
    guarantee, which is the geometric reason the gate is not merely cosmetic.
    """
    cube = 1.0
    v_plain = _mesh_volume(_cut_cone(0.0))
    v_still = _mesh_volume(_cut_cone(0.2, snap_move=False))
    v_moved = _mesh_volume(_cut_cone(0.2, snap_move=True))

    assert v_plain == pytest.approx(cube, abs=1e-6)
    assert v_still == pytest.approx(cube, abs=1e-6)
    assert v_moved == pytest.approx(cube, abs=1e-6), (
        "the move changed the mesh volume by %.3e, which means something "
        "that is not interior was moved" % abs(v_moved - cube))


def test_the_move_is_not_applied_twice():
    """Two blocks project onto the plane, and they overlap.

    cut_utils.py already projected near-plane endpoints of REAL crossings onto
    the cut plane before the move existed. Its set and the snapped set are not
    disjoint: a vertex can be the snap target of one crossed edge while another
    crossed edge through it is held back, because that edge's nearer endpoint
    is a surface vertex, and a held-back edge inserts a real crossing, which
    puts the vertex in the first block's set as well.

    Subtracting the precomputed signed distance then moves such a vertex twice,
    landing it the same distance PAST the plane. On the bunny that showed up as
    a residual of 1.2e-03, exactly the first block's own threshold, and left a
    wound face standing 49 degrees off the plane.

    The geometry below is that configuration deliberately: the centre is within
    both thresholds, corner 4 is pulled to just past the plane so that it is
    nearer than the centre and, being a surface vertex, held back. The three
    preconditions are asserted so the test cannot pass by not reproducing it.
    """
    eps = 0.0001                      # centre standoff, inside the rim-snap eps
    pos = CONE_POS.copy()
    plane_z = 0.5 + eps
    pos[4] = [0.0, 0.0, plane_z + 0.00002]
    origin = np.array([0.0, 0.0, plane_z], dtype=np.float32)
    n = len(pos)

    res = cu._cut_topology_physics(
        CONE_TETS, pos.copy(), np.zeros_like(pos),
        np.ones(n, dtype=np.float32), np.zeros(n, dtype=np.int32), 0.0,
        np.zeros(3, dtype=np.float32), origin, CONE_NRM,
        build_simulator=False, snap_tol=0.2, snap_move=True)
    assert res is not None

    scale = float(np.linalg.norm(pos.max(axis=0) - pos.min(axis=0)))
    rim_eps = scale * 1e-4
    d_centre = float(np.dot(pos[CENTRE] - origin, CONE_NRM))

    # Precondition 1: the rim block would fire on the centre.
    assert abs(d_centre) < rim_eps, (
        "the centre is %.2e from the plane but the rim block only reaches "
        "%.2e, so this geometry does not reproduce the overlap"
        % (abs(d_centre), rim_eps))
    # Precondition 2: a held-back crossing names the centre, putting it in the
    # rim block's set.
    assert any(CENTRE in (int(vi), int(vj)) for _n, vi, vj, _t in res[10]), (
        "no real crossing names the centre, so it is not in the rim block's "
        "set and the overlap is not reproduced")
    # Precondition 3: the centre is also a snap target.
    assert CENTRE in [int(v) for v in res[8]], \
        "the centre was not snapped, so the move does not touch it"

    # The property: projected once, so it lands ON the plane. Applied twice it
    # would sit at +eps, on the far side.
    d_after = float(np.dot(np.asarray(res[1])[CENTRE] - origin, CONE_NRM))
    assert abs(d_after) < 1e-6, (
        "the centre ended %.2e off the plane; +%.2e would mean the projection "
        "was applied twice" % (d_after, abs(d_centre)))


def test_snapped_vertex_is_labelled_by_the_half_that_holds_it():
    """The stuck-on-the-below-half defect, directly."""
    res = _cut_cone(0.2)
    all_tets, n_split, side = res[5], int(res[7]), res[13]

    # The sign rule's answer, which is what the code used to take.
    d_centre = float(np.dot(CONE_POS[CENTRE] - CONE_ORIGIN, CONE_NRM))
    assert d_centre < 0.0, \
        "the centre should sit just BELOW the plane for this to bite"

    rows = [r.tolist() for r in np.asarray(all_tets) if CENTRE in r.tolist()]
    assert rows, "the centre vertex must still be in the mesh"
    n_above = sum(1 for r in rows if not (np.asarray(r) >= n_split).any())
    n_below = len(rows) - n_above

    assert not (n_above and n_below), \
        "a shared original survived in both halves after the remap"
    assert int(side[CENTRE]) == (1 if n_above else -1), (
        "the centre is used in the %s half but labelled %+d; the sign rule "
        "would have said %+d" % ('above' if n_above else 'below',
                                 int(side[CENTRE]),
                                 1 if d_centre >= 0 else -1))

# ---------------------------------------------------------------------------
# 5. SNAPPING AND THE DEBUG FACE COLOURS
#
# Snapping is what makes "on the cut plane" a different set from "index >=
# n_orig": a snapped vertex is an ORIGINAL vertex sitting on the plane, and
# shared_list is where those are recorded. Any code that sorts faces by index
# instead of by plane membership mis-sorts every wound face that holds one.
#
# Measured on the bunny before the repair, three cuts: 52, 43 and 28 snapped
# vertices mis-coloured 583, 493 and 316 wound faces, 4 to 8 per cent of the
# cut surface, because one snapped vertex spoils every face around it. The
# symptom was green patches on the cut surface in the debug view.
#
# The drawn geometry and the exported surface were never affected: both take
# their wound set from the on-plane predicate. This was a colour defect, and
# the test is here rather than in a rendering test because SNAPPING is what
# creates the condition.
# ---------------------------------------------------------------------------

def _colour_case():
    """A face set covering every category, with vertex 7 snapped.

    n_orig is 10, so 10..12 are cut-created. Vertex 7 is an original vertex
    that snapping has placed on the plane.
    """
    faces = np.array([
        [0, 1, 2],      # outer:  nothing on the plane
        [0, 1, 10],     # collar: one cut-created vertex
        [10, 11, 12],   # wound:  all cut-created
        [7, 10, 11],    # wound:  snapped original plus two cut-created
        [0, 7, 10],     # collar: vertex 0 is off the plane
    ], dtype=np.int64)
    return faces, 10, [7]


def _rows(colors, name):
    want = np.asarray(cu.DEBUG_PALETTE[name], dtype=np.float32)
    return np.where(np.all(np.isclose(colors, want), axis=1))[0]


def test_snapped_wound_face_is_coloured_wound_not_collar():
    """The repair: with the seam list, plane membership decides the colour."""
    faces, n_orig, shared = _colour_case()
    colors = cu._compute_debug_face_colors(faces, n_orig, shared)

    assert list(_rows(colors, 'outer')) == [0]
    assert list(_rows(colors, 'collar')) == [1, 4]
    # Row 3 is the one that matters: a wound face holding a snapped original.
    assert list(_rows(colors, 'wound')) == [2, 3]


def test_without_the_seam_list_the_snapped_face_is_mis_coloured():
    """THIS TEST ASSERTS THE DEFECT, so the one above cannot pass vacuously.

    Omitting shared_list leaves the function with only the index test, which
    is what shipped. If this ever stops holding, the fallback has changed and
    the test above is no longer evidence that the seam list is what fixes it.
    """
    faces, n_orig, _shared = _colour_case()
    colors = cu._compute_debug_face_colors(faces, n_orig)

    # Row 3 is a wound face, and without the seam list it comes back collar.
    assert 3 in _rows(colors, 'collar')
    assert 3 not in _rows(colors, 'wound')


def test_a_face_of_only_snapped_originals_is_wound():
    """Every vertex on the plane, none of them cut-created.

    A plane through a layer of existing vertices produces this, and judged by
    index it looks like an ordinary outer face rather than collar, so it is a
    separate failure from the one above: not a wrong category but the exact
    opposite category.
    """
    faces = np.array([[5, 6, 7]], dtype=np.int64)
    colors = cu._compute_debug_face_colors(faces, 10, [5, 6, 7])
    assert list(_rows(colors, 'wound')) == [0]

    plain = cu._compute_debug_face_colors(faces, 10)
    assert list(_rows(plain, 'outer')) == [0]


def test_the_palette_is_what_the_colours_come_from():
    """Figure mode replaces the palette; the classifier must follow it.

    Guards the other half of the same class of defect: a second hard-coded
    copy of the colours would pass every test above and still ignore an
    override.
    """
    faces, n_orig, shared = _colour_case()
    saved = dict(cu.DEBUG_PALETTE)
    try:
        cu.set_face_palette(outer=(0.1, 0.2, 0.3), collar=(0.4, 0.5, 0.6),
                            wound=(0.7, 0.8, 0.9))
        colors = cu._compute_debug_face_colors(faces, n_orig, shared)
        assert np.allclose(colors[3], [0.7, 0.8, 0.9])
        assert np.allclose(colors[0], [0.1, 0.2, 0.3])
    finally:
        cu.DEBUG_PALETTE.clear()
        cu.DEBUG_PALETTE.update(saved)
