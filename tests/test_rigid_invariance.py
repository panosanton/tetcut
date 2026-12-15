"""
Rigid-motion invariance of the corotational elastic force.

A rigid motion deforms nothing, so every nodal elastic force must vanish. This
is not an approximate expectation, it is exact algebra for the implemented
model: setting x = Q X + t for a rotation Q gives Ds = Q Dm, hence

    F = Ds B = Q Dm Dm^-1 = Q

and the polar decomposition of a rotation is R = Q, S = I, so
P = 2 mu (F - R) = 0 and H = -W P B^T = 0.

Rotation invariance is the entire reason to prefer corotational over linear
elasticity, so this is the property the constitutive model exists to provide.
It is also the single most diagnostic cheap test available: it fails if B is
wrong, if the apex convention disagrees between `_init_tet_data` and
`_get_force`, if the force scatter has a sign error, or if the polar
decomposition misbehaves.

Tolerances are expressed as a fraction of the largest nodal force the SAME mesh
produces under a 1% uniform stretch. Absolute force bounds would be meaningless
because they scale with mu, with mesh size and with element volume.
"""
import numpy as np
import pytest

import femkit as fk


E, NU = 1.0e5, 0.3

# Observed worst case over the cases below is ~3.1e-4 of the 1%-stretch force
# (float32 polar decomposition noise), and it comes from the two translating
# cases: translate 10 gives 3.12e-4 and rotate + translate 3.06e-4, where the
# worst rotation-only case is 3.87e-5. Re-measured 2026-12-15; the old comment
# here said ~7.4e-5, which is the rotation-only range and not the worst of
# this list. Half an order of magnitude of headroom, not one.
TOL = 1.0e-3

RIGID_CASES = [
    ('identity',          np.eye(3),                                       (0.0, 0.0, 0.0)),
    ('translate 0.1',     np.eye(3),                                       (0.1, -0.2, 0.3)),
    ('translate 10',      np.eye(3),                                       (10.0, -10.0, 10.0)),
    ('rotate 90 z',       fk.rotation_matrix((0, 0, 1), np.pi / 2),        (0.0, 0.0, 0.0)),
    ('rotate 37 (1,2,3)', fk.rotation_matrix((1, 2, 3), np.radians(37)),   (0.0, 0.0, 0.0)),
    ('rotate 180 (1,1,0)', fk.rotation_matrix((1, 1, 0), np.pi),           (0.0, 0.0, 0.0)),
    ('rotate + translate', fk.rotation_matrix((1, 2, 3), np.radians(37)),  (5.0, -3.0, 2.0)),
]


def _mesh(kind):
    if kind == 'tet':
        return fk.single_tet()
    verts, tets, _vid = fk.grid_mesh(3, 3, 3)
    return verts, tets


@pytest.mark.parametrize('kind', ['tet', 'grid'])
@pytest.mark.parametrize('label,A,b', RIGID_CASES, ids=[c[0] for c in RIGID_CASES])
def test_rigid_motion_produces_no_force(kind, label, A, b):
    verts, tets = _mesh(kind)
    sim = fk.make_sim(verts, tets, E, NU)
    ref = fk.force_scale(sim, verts, strain=0.01)
    worst = float(np.abs(fk.elastic_forces(sim, fk.apply_affine(verts, A, b))).max())
    assert worst / ref < TOL, (
        '%s on %s: spurious force %.4g is %.3g of the 1%%-stretch force %.4g'
        % (label, kind, worst, worst / ref, ref))


@pytest.mark.parametrize('kind', ['tet', 'grid'])
def test_random_rotations_produce_no_force(kind):
    """Fifty random orientations, so the result does not depend on a lucky axis."""
    verts, tets = _mesh(kind)
    sim = fk.make_sim(verts, tets, E, NU)
    ref = fk.force_scale(sim, verts, strain=0.01)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(50):
        Q = fk.rotation_matrix(rng.normal(size=3), rng.uniform(0.0, 2.0 * np.pi))
        worst = max(worst, float(np.abs(fk.elastic_forces(sim, fk.apply_affine(verts, Q))).max()))
    assert worst / ref < TOL, 'worst random rotation: %.3g of reference' % (worst / ref)


def test_translation_invariance_degrades_far_from_the_origin():
    """
    A characterisation, not a pass/fail of the model: translation invariance is
    exact in real arithmetic but not in float32, because the force depends on
    DIFFERENCES of coordinates. Translating the mesh far from the origin makes
    those differences cancel leading digits, and the spurious force grows.

    Measured on the 3x3x3 unit grid (cell size 1/3, so coordinates are not
    exactly representable): the residual rises from ~4e-5 of the 1%-stretch
    force at an offset of 0.1 to ~1.8e-2 at an offset of 1000.

    The practical consequence is a modelling rule: keep meshes near the origin.
    The bound below is a regression guard on a known and accepted limitation.
    """
    verts, tets, _vid = fk.grid_mesh(3, 3, 3)
    sim = fk.make_sim(verts, tets, E, NU)
    ref = fk.force_scale(sim, verts, strain=0.01)

    ratios = {}
    for offset in (0.1, 1.0, 10.0, 100.0, 1000.0):
        x = fk.apply_affine(verts, np.eye(3), (offset, -offset, offset))
        ratios[offset] = float(np.abs(fk.elastic_forces(sim, x)).max()) / ref

    assert ratios[0.1] < TOL, 'near-origin translation should be clean: %r' % ratios
    assert ratios[1000.0] < 0.05, (
        'far-field translation error exceeded its documented bound: %r' % ratios)
    # The degradation itself is the point; if it ever stops happening, the
    # comment above is stale and should be revisited.
    assert ratios[1000.0] > ratios[0.1], (
        'expected float32 cancellation to worsen with distance: %r' % ratios)
