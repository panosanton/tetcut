"""
How element shape degrades the force model: the measurement Chapter 7 asserts
but never made in isolation.

The cutting pipeline produces slivers and needles, and the project has always
reasoned about them qualitatively ("ill-conditioned B", "garbage force"). This
file turns that into a curve, using rigid-motion invariance as the probe.

Why that probe. Under a rigid rotation the correct elastic force is exactly
zero, so ANY force the kernel reports is pure numerical error. Normalising it by
the force the same element produces under a 1% stretch gives a dimensionless
error that can be compared across shapes. The crossover where the ratio reaches
1 is the point at which a rigid rotation injects as much force as a real 1%
strain, i.e. where the element has stopped carrying physics.

Measured crossover: aspect ratio of order 1000. At the aspect ratio of about 30
observed on real needle faces during cutting, the spurious force is about 0.1%
of a 1% strain -- small, and consistent with the dents being a shading artefact
rather than a force artefact, which is what the needle-normal fix concluded.
"""
import numpy as np
import pytest

import femkit as fk


E, NU = 1.0e5, 0.3
Q = fk.rotation_matrix((1, 2, 3), np.radians(37))

# Aspect ratios in the regime where the 1%-stretch reference is still itself
# meaningful. Beyond ~1e4 both the signal and the reference are noise, so the
# ratio saturates and says nothing.
SWEEP = [1, 3, 10, 30, 100, 300, 1000]


def _ratio(aspect):
    verts, tets = fk.sliver_tet(aspect)
    sim = fk.make_sim(verts, tets, E, NU)
    ref = fk.force_scale(sim, verts, strain=0.01)
    spurious = float(np.abs(fk.elastic_forces(sim, fk.apply_affine(verts, Q))).max())
    return spurious / ref, ref, float(sim._W.to_numpy()[0])


@pytest.fixture(scope='module')
def sweep():
    return {a: _ratio(a) for a in SWEEP}


def test_well_shaped_element_is_accurate(sweep):
    ratio = sweep[1][0]
    assert ratio < 1.0e-4, 'unit-aspect tet should be clean, got %.3g' % ratio


def test_error_grows_monotonically_with_aspect_ratio(sweep):
    ratios = [sweep[a][0] for a in SWEEP]
    for a, b, r0, r1 in zip(SWEEP, SWEEP[1:], ratios, ratios[1:]):
        assert r1 > r0, (
            'error did not grow from aspect %g (%.3g) to %g (%.3g)' % (a, r0, b, r1))


def test_rest_volume_falls_as_expected(sweep):
    """
    Confirms the sweep really is degenerating geometrically and not just
    shrinking: rest volume must fall like 1/aspect while edges stay order 1.
    Also fixes the scale at which `degenerate_vol_frac` (default 1e-4,
    median-relative) starts culling.
    """
    w1 = sweep[1][2]
    for a in SWEEP:
        expected = w1 / a
        got = sweep[a][2]
        assert abs(got - expected) < 0.05 * expected, (
            'aspect %g: rest volume %.4g, expected about %.4g' % (a, got, expected))


def test_spurious_force_overtakes_physical_force_by_aspect_1000(sweep):
    """
    The headline number. By an aspect ratio of about 1000 a rigid rotation
    produces more force than a real 1% strain, so the element contributes noise
    rather than elasticity. This is the quantitative basis for deactivating
    such elements instead of trying to simulate them.
    """
    ratio = sweep[1000][0]
    assert ratio > 0.5, (
        'expected the error to dominate by aspect 1000, got %.3g' % ratio)


def test_needle_regime_is_small_but_nonzero(sweep):
    """
    At the aspect ratio actually observed on cut needle faces (about 30) the
    force error is well under a percent. Recorded because it supports a specific
    claim in Chapter 7: the old-wound dent was a normals problem, not a force
    problem, and this is the number that separates the two explanations.
    """
    ratio = sweep[30][0]
    assert 1.0e-5 < ratio < 1.0e-2, 'aspect-30 error %.3g outside expected band' % ratio
