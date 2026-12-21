"""What the dataset exporters must guarantee about what they write.

These started as throwaway validators written while migrating the FEM export
path, and every one of them caught something. They are here because the
failures they caught were all silent: a file that loads, has the right keys and
the right dtypes, and is still wrong.

Four properties, each with a defect behind it:

1. THE STATIC GRAPH MATCHES THE TRAJECTORY. Under a progressive cut the mesh
   is still unsplit when setup_cut returns -- the superset layout is built on
   the first advance_blade call -- so a graph captured at setup describes the
   pre-cut mesh. Measured before the fix as per-vertex arrays of length 2,934
   against a recorded N of 3,972. `test_graph_capture_must_be_at_the_end`
   asserts the early capture is still wrong, so the reason HeadlessSim captures
   late cannot quietly stop applying.

2. A SNAPSHOT TAKEN LATE MUST NOT READ MUTATED STATE. Moving the capture to
   the end of the run exposed a coupling: advance_blade zeroes a cutting
   spring's stiffness when it breaks, and all of them have broken by then, so
   reading live values reports zero stiffness for exactly the springs the cut
   consists of. setup_cut snapshots them instead.

3. THE EXPORTED SURFACE IS A CLOSED MANIFOLD. Re-deriving a surface from the
   exported element array does not work, because that array is the full
   superset of sub-elements and the splits are not always conforming: measured
   at 862 non-manifold edges and 31 holes, and 736 non-manifold edges even when
   restricted to the physically active elements. Only the renderer's filtered
   selection closes, which is why the export reuses it.

4. THE RENDERER AND THE EXPORT PICK THE SAME FACES. They share
   _select_surface_rows for that reason. No test imports the render module, so
   nothing else would notice the two drifting apart.

Plus the exporter's own refusal of a Poisson ratio its solver warns about,
which is pure validation and costs nothing to check.

The cut here runs with a deliberately fast blade so the sweep is a couple of
hundred frames instead of sixteen hundred. That changes how many elements split
per grow, not what the invariants are.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from tetcut.assets import models_path
from tetcut.cutting.cut_utils import (_orient_faces_outward,
                                      _select_surface_rows)
from tetcut.headless import HeadlessSim
from tetcut.meshing.build import build_tetrahedral
from tetcut.methods.simulation_method import FEMMethod, SpringMassMethod

_REPO_ROOT = Path(__file__).resolve().parents[1]

# A fast blade: the sweep length is geometric, so this is the one knob that
# shortens the test without changing what is being asserted.
_FAST_BLADE = 4.0

_FEM_PARAMS = dict(
    young_modulus=7.5e4, poisson_ratio=0.30, density=1000.0,
    time_step=0.01, gravity=[0.0, 0.0, 0.0], v_max=20.0,
    damping=2.0, stiffness=200.0, opening_speed=5.0,
    opening_ramp_frames=20, blade_speed=_FAST_BLADE,
)

_SM_PARAMS = dict(
    stiffness=200.0, damping=3.5, total_mass=100.0, time_step=0.005,
    substeps=4, gravity=[0.0, 0.0, 0.0], opening_speed=20.0,
    blade_speed=_FAST_BLADE, v_max=20.0, spring_damping=2.0,
    opening_ramp_frames=20,
)


def _plane():
    normal = np.array([0.48749036, 0.0231743, -0.87282085], dtype=np.float32)
    normal /= np.linalg.norm(normal)
    origin = np.array([0.31029662, 0.01475087, -0.55556661], dtype=np.float32)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(normal, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    blade = ref - float(np.dot(ref, normal)) * normal
    blade /= np.linalg.norm(blade)
    return normal, origin, blade


@pytest.fixture(scope='module')
def sphere():
    return build_tetrahedral('sphere_tet', models_path() / 'sphere.obj')


@pytest.fixture(scope='module')
def fem_export(sphere):
    """One recorded FEM run, shared by every test that reads exported data."""
    method = FEMMethod(cg_iters=25, sliver_vol_threshold=1e-5,
                       progressive_cut=True)
    method.initialize(sphere, _FEM_PARAMS)
    normal, origin, blade = _plane()
    sim = HeadlessSim(method, normal, origin, blade)
    data = sim.run_and_record(settle_steps=20, record_every=10)
    assert data is not None, "the cut missed the mesh; the fixture plane is wrong"
    return method, data


@pytest.fixture(scope='module')
def spring_export(sphere):
    method = SpringMassMethod()
    method.initialize(sphere, _SM_PARAMS)
    normal, origin, blade = _plane()
    sim = HeadlessSim(method, normal, origin, blade)
    data = sim.run_and_record(settle_steps=20, record_every=10)
    assert data is not None, "the cut missed the mesh; the fixture plane is wrong"
    return method, data


# ---------------------------------------------------------------------------
# 1. The static graph has to describe the recorded mesh
# ---------------------------------------------------------------------------

def test_graph_arrays_match_the_trajectory(fem_export):
    _method, d = fem_export
    n = d['positions'].shape[1]
    assert d['masses'].shape == (n,)
    assert d['fixed'].shape == (n,)
    assert d['rest_positions'].shape == (n, 3)
    assert int(d['n_phys']) == n
    tets = d['tetrahedra']
    assert int(tets.min()) >= 0 and int(tets.max()) < n


def test_graph_capture_must_be_at_the_end(sphere):
    """The early capture is still wrong, so capturing late still matters.

    If a future change makes setup_cut build the full topology, this test
    fails and the ordering in HeadlessSim can be revisited deliberately rather
    than by accident.
    """
    method = FEMMethod(cg_iters=25, sliver_vol_threshold=1e-5,
                       progressive_cut=True)
    method.initialize(sphere, _FEM_PARAMS)
    normal, origin, blade = _plane()
    assert method.setup_cut(normal, origin, blade)

    early = method.get_graph_data()
    n_early = len(early['masses'])
    assert len(method._seam_pairs) == 0, \
        "progressive setup_cut built seam pairs; the premise has changed"

    # The blade must start before the first seam even though _seam_pairs is
    # empty here. The base property reads _seam_pairs[0] and would return 0.0,
    # which put the sweep in the middle of the schedule; FEMMethod overrides it
    # to fall back on _split_schedule.
    sched = np.asarray(method._split_schedule)[np.asarray(method._crossing_mask)]
    assert method.initial_blade_travel < float(sched.min()), (
        "the sweep would start after the earliest element due to split, so the "
        "seams behind that point release in a single frame")

    travel = method.initial_blade_travel
    done = False
    while not done:
        travel += method.blade_speed * method.time_step
        done = method.advance_blade(travel)
        method.step(method.time_step)

    late = method.get_graph_data()
    assert len(late['masses']) > n_early, (
        "the graph captured at setup has as many vertices as the one captured "
        "at the end, so this test no longer demonstrates anything")
    assert len(late['seam_separation']) > 0


def test_the_blade_sweep_covers_the_whole_seam_schedule(fem_export):
    """The sweep must start before the first seam, not in the middle of them.

    This is the shape of a fixed defect: FEMMethod inherited an
    initial_blade_travel that read _seam_pairs[0], which progressive cutting
    has not populated at setup, so it fell through to 0.0 and the sweep began
    mid-schedule. Measured then as a schedule spanning [-3.948, 3.948] against
    a sweep that ran [0.005, 3.950], which released about half the seams in one
    frame.

    The tolerance is one recording interval, because blade_progress is
    subsampled at record_every and so its first sample already lags the blade's
    true start. That slack is 0.4 here against a defect signature of about 4.
    """
    _method, d = fem_export
    seam = d['seam_separation']
    assert len(seam) > 0
    bp = d['blade_progress']
    travel = seam[:, 2]

    interval = _FAST_BLADE * _FEM_PARAMS['time_step'] * 10
    assert float(bp.min()) - float(travel.min()) <= 1.5 * interval, (
        "the blade starts after the earliest seam, so the seams behind it "
        "release together instead of progressively")
    assert float(travel.max()) <= float(bp.max()) + 1.5 * interval, (
        "the blade finishes before the last seam")


def test_seam_vertex_indices_survive_float32(fem_export):
    """seam_separation packs vertex indices as floats, so they must round-trip.

    float32 is exact for integers to 2**24, which is why this field is excluded
    from the exporter's float16 downcast list: float16 would only be exact to
    2048.
    """
    _method, d = fem_export
    seam = d['seam_separation']
    for col in (0, 1):
        assert np.array_equal(seam[:, col], seam[:, col].astype(np.int64))


# ---------------------------------------------------------------------------
# 2. A late snapshot must not read state the sweep has mutated
# ---------------------------------------------------------------------------

def test_cutting_spring_stiffness_is_not_zero_at_capture(spring_export):
    method, d = spring_export
    ns = int(d['n_structural'])
    sk = d['stiffnesses_max']
    assert len(sk) > ns, "no cutting springs in the recording"
    assert (sk[ns:] > 0).all(), (
        "cutting springs recorded with zero stiffness: the capture is reading "
        "live values after advance_blade zeroed them, instead of the setup-time "
        "snapshot")
    live = np.asarray(method._simulator._sk, dtype=np.float32)
    assert (live[ns:] == 0).any(), (
        "no cutting spring has been zeroed by the end of the sweep, so this "
        "test is not exercising the coupling it exists for")


def test_every_cutting_spring_has_a_break_distance(spring_export):
    _method, d = spring_export
    ns = int(d['n_structural'])
    brk = d['spring_break_at']
    assert np.isfinite(brk[ns:]).all()
    assert np.isinf(brk[:ns]).all()


# ---------------------------------------------------------------------------
# 3. The exported surface is a mesh a consumer can rebuild
# ---------------------------------------------------------------------------

def test_surface_is_self_contained(fem_export):
    _method, d = fem_export
    faces = d['surface_faces'].astype(np.int64)
    smap = d['surface_map'].astype(np.int64)
    n = d['positions'].shape[1]
    s = len(smap)

    assert int(d['n_surface_faces']) == len(faces)
    assert int(d['n_surface_verts']) == s
    assert int(faces.min()) >= 0 and int(faces.max()) < s, \
        "faces must index the surface vertex list, not the element one"
    assert len(np.unique(faces)) == s, "a surface vertex no face uses"
    assert int(smap.min()) >= 0 and int(smap.max()) < n
    assert len(np.unique(smap)) == s
    assert s < n, "the surface should be a strict subset of the volume"


def test_surface_is_a_closed_manifold(fem_export):
    _method, d = fem_export
    faces = d['surface_faces'].astype(np.int64)
    srt = np.sort(faces, axis=1)
    assert len(np.unique(srt, axis=0)) == len(faces), "duplicate faces"
    assert (srt[:, 0] != srt[:, 1]).all() and (srt[:, 1] != srt[:, 2]).all(), \
        "degenerate face"
    edges = np.sort(faces[:, [0, 1, 1, 2, 0, 2]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert (counts == 2).all(), (
        f"{int((counts == 1).sum())} holes and "
        f"{int((counts > 2).sum())} non-manifold edges")


def test_surface_winds_outward(fem_export):
    """Divergence theorem: a closed outward-wound surface encloses a positive
    volume. Checked on the deformed last frame too, not just the rest state."""
    _method, d = fem_export
    faces = d['surface_faces'].astype(np.int64)
    smap = d['surface_map'].astype(np.int64)
    for frame in (0, -1):
        v = d['positions'][frame][smap][faces].astype(np.float64)
        signed = np.einsum('ij,ij->i', v[:, 0],
                           np.cross(v[:, 1], v[:, 2])) / 6.0
        assert signed.sum() > 0, f"inward winding at frame {frame}"


def test_wound_faces_are_built_from_cut_created_vertices(fem_export):
    _method, d = fem_export
    faces = d['surface_faces'].astype(np.int64)
    smap = d['surface_map'].astype(np.int64)
    kind = d['surface_face_kind']
    n_orig = int(d['n_orig'])
    assert (kind == 0).any() and (kind == 1).any(), \
        "the export should distinguish original boundary from wound"
    wound_elem = smap[np.unique(faces[kind == 1])]
    assert (wound_elem >= n_orig).all(), (
        "a wound face references an original vertex; the cut surface should be "
        "built only from vertices the cut created")


def test_the_surface_reconstructs_and_deforms(fem_export):
    """The whole point: positions plus the map plus the faces is a moving mesh."""
    _method, d = fem_export
    faces = d['surface_faces'].astype(np.int64)
    smap = d['surface_map'].astype(np.int64)
    surf = d['positions'][:, smap]

    assert surf.shape[1] == len(smap)
    assert np.isfinite(surf).all()
    extent = float((surf[0].max(0) - surf[0].min(0)).max())
    assert np.linalg.norm(surf - surf[0], axis=-1).max() > 1e-3 * extent

    def area(p):
        v = p[faces]
        return float(np.linalg.norm(
            np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum() / 2)
    assert area(surf[0]) > 0 and area(surf[-1]) > 0


def test_the_element_boundary_is_not_a_substitute(fem_export):
    """Why the surface is exported at all rather than left to be re-derived.

    If this ever stops holding, the element array has become a conforming
    complex and the export could be simplified. Until then, re-deriving is
    wrong and the field has to be there.
    """
    _method, d = fem_export
    tets = d['tetrahedra'].astype(np.int64)
    f = np.sort(tets[:, [0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3]].reshape(-1, 3),
                axis=1)
    _, counts = np.unique(f, axis=0, return_counts=True)
    assert (counts > 2).any(), (
        "the element array's face incidence is now manifold, so the exported "
        "surface may no longer need to come from the renderer's selection")


# ---------------------------------------------------------------------------
# 4. The renderer and the export must pick the same faces
# ---------------------------------------------------------------------------

def test_export_surface_equals_the_renderer_selection(fem_export):
    method, d = fem_export
    cache = method._precomp_render_cache
    if cache is None:
        pytest.skip("no face table: this run took the one-shot path")

    outer_rows, wound_rows = _select_surface_rows(cache, method._split_mask)
    pos = method.get_positions()
    outer = _orient_faces_outward(cache['face_verts'][outer_rows],
                                  cache['face_fourth'][outer_rows], pos)
    wound = _orient_faces_outward(cache['face_verts'][wound_rows],
                                  cache['face_fourth'][wound_rows], pos)
    expected = np.vstack([outer, wound]).astype(np.int64)

    smap = d['surface_map'].astype(np.int64)
    got = smap[d['surface_faces'].astype(np.int64)]

    assert len(got) == len(expected)
    assert np.array_equal(np.sort(np.sort(got, axis=1), axis=0),
                          np.sort(np.sort(expected, axis=1), axis=0))
    kind = d['surface_face_kind']
    assert int((kind == 0).sum()) == len(outer)
    assert int((kind == 1).sum()) == len(wound)


# ---------------------------------------------------------------------------
# 5. The exporter refuses what the solver warns about
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def exporter():
    """tools/ is not a package, so the spec module is loaded by path."""
    path = _REPO_ROOT / 'tools' / 'export_dataset.py'
    spec = importlib.util.spec_from_file_location('export_dataset_under_test',
                                                  path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize('nu,tangent,refused', [
    (0.30, False, False),           # the shipped default
    (0.40, False, True),            # the regime the solver warns about
    (0.40, True, False),            # allowed once the tangent is on
    (0.35, False, True),            # exactly at the threshold
    (0.349, False, False),          # just under it
    ([0.30, 0.45], False, True),    # a range whose top crosses
    ([0.25, 0.34], False, False),   # a range entirely under
])
def test_poisson_tangent_pair_is_validated(exporter, nu, tangent, refused):
    import copy
    spec = copy.deepcopy(exporter.EXPORT)
    spec['backend'] = 'fem'
    spec['inputs']['poisson_ratio'] = nu
    spec['inputs']['corotational_tangent'] = tangent
    if refused:
        with pytest.raises(ValueError) as e:
            exporter.validate(spec)
        msg = str(e.value)
        assert 'poisson_ratio' in msg and 'corotational_tangent' in msg, \
            "the refusal must name the key and the way out"
    else:
        exporter.validate(spec)


def test_the_threshold_matches_the_solver(exporter):
    """The exporter's threshold and the solver's warning must agree.

    Two copies of 0.35 that can drift apart is the failure this guards: the
    exporter would accept a configuration the solver then warns about.
    """
    import re
    src = (_REPO_ROOT / 'src' / 'tetcut' / 'fem' / 'simulator.py').read_text(
        encoding='utf-8')
    hits = re.findall(r'if nu < (0\.\d+):', src)
    assert hits, "the solver's Poisson warning threshold could not be found"
    assert float(hits[0]) == exporter.NU_TANGENT_THRESHOLD


def test_the_spec_default_is_accepted(exporter):
    """A guard that refuses the shipped configuration is worse than none."""
    exporter.validate(exporter.EXPORT)
