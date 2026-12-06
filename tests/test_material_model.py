"""
What material the implemented model actually realises.

`_FEMSimulator.__init__` computes a Lame parameter `self._la` from the Poisson
ratio. Until 2026-10-26 nothing ever read it: the stress was

    P = 2 mu (F - R)

with no volumetric term, which at small strain is P = 2 mu epsilon. Isotropic
linear elasticity is P = 2 mu epsilon + lambda tr(epsilon) I, so the model was
the lambda = 0 case. Converting back:

    nu_eff = 0                             for every value of poisson_ratio
    E_eff  = 2 mu = E / (1 + nu)

That is what `femkit.make_sim` builds when no flag is passed, and the first
group of tests here pins it, because the project's EARLIER measurements were
taken that way and must stay reproducible.

It is not the production default. `_FEMSimulator` takes `volumetric=True`,
`FEMMethod` documents the same, `examples/fem_cut.py` enables it, and the
delivered benchmark run records `volumetric=True`. Only this harness defaults
it off, so that each test can pass the flag it is about.

The volumetric term now exists behind `volumetric=True`, and the second group
checks it: that the requested (E, nu) are realised, that a real Poisson effect
appears, that the Taichi kernel agrees with the float64 NumPy twin, and that
rigid invariance survives. Whether a linear tetrahedron can usefully represent
a nearly incompressible material is a different question, answered by
`test_cantilever.py::test_volumetric_locking`.

This was a correctness finding about parameter calibration, not a crash: the
simulation looks entirely plausible either way, which is precisely why it went
unnoticed. Tests like these are the only thing that catches it.
"""
import numpy as np
import pytest

import femkit as fk


NX = NY = NZ = 3


def test_the_harness_default_is_the_lambda_zero_material():
    """
    `femkit.make_sim` with no flag must keep building the lambda = 0 material,
    because the project's earlier measurements were taken that way and the
    tests documenting the rest-shape operator depend on it.

    This pins the HARNESS default, not the product's. `_FEMSimulator` itself
    takes volumetric=True; see `femkit.make_sim`'s docstring for why the two
    differ on purpose.
    """
    sim = fk.make_sim(*fk.single_tet(), young_modulus=1.0e5, poisson_ratio=0.3)
    assert sim._la > 0.0, 'the Lame lambda should still be computed'
    assert sim._la_eff == 0.0, ('make_sim with no flag must build the '
                                'lambda = 0 material')
    eff = sim.effective_constants()
    assert eff['volumetric'] is False
    assert eff['poisson_ratio'] == 0.0
    assert abs(eff['young_modulus'] - 1.0e5 / 1.3) < 1.0


@pytest.mark.parametrize('nu', [0.0, 0.1, 0.3, 0.45, 0.49])
def test_only_the_shear_modulus_enters(nu):
    """
    For a fixed Young's modulus, stiffness must scale exactly as
    mu = E / (2(1+nu)), so forces at a given deformation scale as 1/(1+nu).
    An implementation that used lambda would not follow this law, and in
    particular would stiffen sharply as nu approaches 0.5.
    """
    verts, tets, _vid = fk.grid_mesh(NX, NY, NZ)
    deformed = fk.apply_affine(verts, np.diag([1.01, 1.0, 1.0]))

    f0 = np.abs(fk.elastic_forces(
        fk.make_sim(verts, tets, 1.0e5, 0.0), deformed)).max()
    fn = np.abs(fk.elastic_forces(
        fk.make_sim(verts, tets, 1.0e5, nu), deformed)).max()

    assert abs(f0 / fn - (1.0 + nu)) < 1.0e-4, (
        'force ratio f(nu=0)/f(nu=%.2f) = %.6f, expected (1+nu) = %.6f'
        % (nu, f0 / fn, 1.0 + nu))


@pytest.mark.parametrize('nu', [0.0, 0.3, 0.49])
def test_effective_poisson_ratio_is_zero(nu):
    """
    A uniaxial stretch with NO lateral contraction is an exact equilibrium of
    this model, for any nominal Poisson ratio.

    Proof, and what the test checks: for F = diag(1+e, 1, 1) the polar factor is
    R = I, so P = diag(2 mu e, 0, 0). The stress has no transverse components at
    all, so the lateral surfaces are traction-free and the interior is in
    balance -- which is the definition of nu = 0. For a material with nu > 0 the
    same configuration would require lateral confining traction, and the lateral
    boundary nodes would carry net force.

    So: stretch along x only, then assert that the lateral (y-max) boundary
    carries no net force while the axial (x-max) boundary does.
    """
    verts, tets, vid = fk.grid_mesh(NX, NY, NZ)
    sim = fk.make_sim(verts, tets, 1.0e5, nu)
    ref = fk.force_scale(sim, verts, strain=0.01)
    f = fk.elastic_forces(sim, fk.apply_affine(verts, np.diag([1.01, 1.0, 1.0])))

    lateral = np.array([vid(i, NY, k)
                        for k in range(NZ + 1) for i in range(1, NX)])
    axial = np.array([vid(NX, j, k)
                      for k in range(NZ + 1) for j in range(NY + 1)])

    lat = float(np.abs(f[lateral]).max())
    ax = float(np.abs(f[axial]).max())

    assert lat / ref < 1.0e-3, (
        'lateral surface is not traction-free (%.3g of reference), so the '
        'effective Poisson ratio is not zero' % (lat / ref))
    assert ax > 0.1 * ref, (
        'sanity: the axial surface must carry the stretch traction, got %.3g' % ax)


@pytest.mark.parametrize('nu', [0.0, 0.1, 0.3, 0.45])
def test_volumetric_term_realises_the_requested_constants(nu):
    """
    With `volumetric=True` the simulator must report exactly the (E, nu) it was
    given. This is the arithmetic check on the new term; whether the ELEMENT can
    represent that material is a separate question, answered by
    test_cantilever.py::test_volumetric_locking.
    """
    E = 1.0e5
    sim = fk.make_sim(*fk.single_tet(), young_modulus=E, poisson_ratio=nu,
                      volumetric=True)
    eff = sim.effective_constants()
    assert eff['volumetric'] is True
    assert abs(eff['young_modulus'] - E) < 1.0e-6 * E, (
        'realised E = %.6g, requested %.6g' % (eff['young_modulus'], E))
    assert abs(eff['poisson_ratio'] - nu) < 1.0e-9, (
        'realised nu = %.9f, requested %.9f' % (eff['poisson_ratio'], nu))


@pytest.mark.parametrize('nu', [0.3, 0.45])
def test_volumetric_term_produces_a_real_poisson_effect(nu):
    """
    The physical check, and the mirror image of
    test_effective_poisson_ratio_is_zero: with the volumetric term on, a
    uniaxial stretch WITHOUT lateral contraction is no longer an equilibrium,
    because lateral confining traction is now needed. So the lateral boundary
    must carry force where previously it carried none.
    """
    verts, tets, vid = fk.grid_mesh(NX, NY, NZ)
    sim = fk.make_sim(verts, tets, 1.0e5, nu, volumetric=True)
    ref = fk.force_scale(sim, verts, strain=0.01)
    f = fk.elastic_forces(sim, fk.apply_affine(verts, np.diag([1.01, 1.0, 1.0])))
    lateral = np.array([vid(i, NY, k)
                        for k in range(NZ + 1) for i in range(1, NX)])
    lat = float(np.abs(f[lateral]).max()) / ref
    assert lat > 0.05, (
        'lateral traction %.3g of reference: the volumetric term is not acting' % lat)


def test_gpu_volumetric_matches_the_numpy_reference():
    """
    The new stress term in the Taichi kernel against the float64 NumPy twin,
    the same check test_patch_test applies to the deviatoric term. Without this
    the reference used by the cantilever study would be unvalidated for
    volumetric runs.
    """
    E, nu = 1.0e5, 0.3
    verts, tets, _vid = fk.grid_mesh(NX, NY, NZ)
    mu = E / (2.0 * (1.0 + nu))
    lam = fk.lame_lambda(E, nu)
    sim = fk.make_sim(verts, tets, E, nu, volumetric=True)
    ref = fk.force_scale(sim, verts, strain=0.01)
    x = fk.apply_affine(verts, np.array([[1.020, 0.010, 0.000],
                                         [0.000, 0.990, 0.015],
                                         [0.005, 0.000, 1.010]]))
    f_gpu = fk.elastic_forces(sim, x)
    f_ref = fk.reference_forces_vec(verts, tets, x, mu, lam)
    worst = float(np.abs(f_gpu - f_ref).max())
    assert worst / ref < 1.0e-3, (
        'GPU vs NumPy with volumetric term: %.4g = %.3g of reference'
        % (worst, worst / ref))


def test_volumetric_term_keeps_rigid_invariance():
    """
    The new term must not break the property the whole model rests on. It is
    multiplied by tr(R^T F - I), which is zero for a rigid motion, so invariance
    should survive -- but that is worth checking rather than assuming.
    """
    verts, tets, _vid = fk.grid_mesh(NX, NY, NZ)
    sim = fk.make_sim(verts, tets, 1.0e5, 0.45, volumetric=True)
    ref = fk.force_scale(sim, verts, strain=0.01)
    Q = fk.rotation_matrix((1, 2, 3), np.radians(37))
    worst = float(np.abs(fk.elastic_forces(sim, fk.apply_affine(verts, Q, (5.0, -3.0, 2.0)))).max())
    assert worst / ref < 1.0e-3, (
        'volumetric term broke rigid invariance: %.3g of reference' % (worst / ref))


def test_effective_youngs_modulus_is_two_mu():
    """
    The number to use in any analytical comparison. Stated as a test so that
    the thesis figure and the code cannot drift apart.
    """
    E, nu = 1.0e5, 0.3
    mu, E_eff, nu_eff = fk.effective_constants(E, nu)
    sim = fk.make_sim(*fk.single_tet(), young_modulus=E, poisson_ratio=nu)
    assert abs(sim._mu - mu) < 1.0e-6 * mu
    assert abs(E_eff - E / (1.0 + nu)) < 1.0e-9 * E
    assert nu_eff == 0.0
    assert E_eff < E, 'the realised modulus is softer than the nominal one'
