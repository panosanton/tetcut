"""
Cantilever under self-weight, against the Euler-Bernoulli solution.

This is the only test in the suite that checks ACCURACY rather than
correctness: it asks whether the material parameters are calibrated, i.e.
whether E really behaves as a Young's modulus in pascals. Nothing else in the
project establishes that.

Reference solution, uniformly loaded cantilever:

    delta_tip = q L^4 / (8 E I),   q = rho b h g,   I = b h^3 / 12

evaluated with E_eff = 2 mu, since the model has no volumetric term
(see test_material_model).

Two implementation decisions are worth stating, because both were forced by
measurement.

Why the solve is float64 NumPy and not the GPU kernel. At equilibrium the
nodal elastic terms are a large cancellation: for this beam they are of order
600x the nodal weight they must sum to. Float32 force noise (about 1e-4 of a
1%-strain force, dominated by the polar decomposition) therefore exceeds the
gravity load being balanced, and the relative residual cannot be driven below
order 1 -- it gets WORSE with refinement, since the per-node load shrinks while
the cancellation grows. The NumPy reference is validated against the GPU kernel
to float32 roundoff in test_patch_test, so this tests the same model in
arithmetic that can resolve the answer.

Why a quasi-Newton solve and not the time integrator. `step()` cannot reach this
equilibrium in reasonable time. Measured: 4,000 steps at dt=0.05 reached 54% of
the converged deflection and was still creeping, because the solver's Jacobian
omits dR/dF (see test_stiffness_operator) and bending is rotation-dominated, so
the implicit step is a badly scaled Newton step. A divergence was also
recorded at dt=0.5 with 400 CG iterations on this clean mesh, but it does
NOT reproduce against the delivered module: re-run, that configuration
creeps monotonically to a tip deflection of 0.011065, agreeing with the
static solve to three significant figures. The original run was made against
the earlier frozen implementation. See the open-problem section of the
thesis's degeneracy chapter; do not quote the divergence as current. Both are
recorded in the thesis notes as findings; neither is a usable path to a static
solution.

Expected result, and the reason this is reported as a convergence study rather
than a single number: linear tetrahedra cannot represent a bending strain field
within an element, so they are far too stiff in bending and approach the
analytical deflection from below as the mesh refines. A coarse mesh being 4x too
stiff is the correct behaviour of the element, not a bug.
"""
import numpy as np
import pytest

import femkit as fk

pytest.importorskip('scipy', reason='the static solve needs SciPy')

L, BW, HH = 1.0, 0.1, 0.1
RHO, G = 1000.0, 9.81
NU = 0.0                 # so nominal and effective constants coincide
E = 7.36e7               # chosen to put the tip deflection near L/50

# (nx, ny, nz) ladder, refining length and cross-section together. Kept small so
# the suite stays usable; tools/verify_fem.py runs the full ladder.
LADDER = [(5, 1, 1), (10, 1, 1), (10, 2, 2), (20, 2, 2)]


def analytic_tip():
    _mu, e_eff, _nu = fk.effective_constants(E, NU)
    I = BW * HH ** 3 / 12.0
    q = RHO * BW * HH * G
    return q * L ** 4 / (8.0 * e_eff * I)


def solve_level(nx, ny, nz):
    mu, _e, _n = fk.effective_constants(E, NU)
    verts, tets, vid = fk.grid_mesh(nx, ny, nz, size=(L, BW, HH))
    n = len(verts)
    fixed = np.zeros(n, dtype=np.int32)
    for k in range(nz + 1):
        for j in range(ny + 1):
            fixed[vid(0, j, k)] = 1

    # Use the simulator's own lumped masses, so the load matches what the
    # simulation would actually apply rather than an idealised one.
    sim = fk.make_sim(verts, tets, E, NU, density=RHO, fixed=fixed)
    masses = sim._masses.to_numpy()[:n].astype(np.float64)
    fext = np.zeros((n, 3))
    fext[:, 2] = -G * masses

    pos, iters, resid = fk.static_solve(verts, tets, mu, fext, fixed,
                                        tol=1.0e-10, max_iter=4000)
    tip = [vid(nx, j, k) for k in range(nz + 1) for j in range(ny + 1)]
    deflection = -float(np.mean(pos[tip, 2] - verts[tip, 2]))
    return dict(cells=(nx, ny, nz), verts=n, tets=len(tets),
                tip=deflection, ratio=deflection / analytic_tip(),
                iters=iters, resid=resid, masses=masses.sum())


@pytest.fixture(scope='module')
def ladder():
    return [solve_level(*c) for c in LADDER]


def test_total_mass_matches_the_analytical_volume(ladder):
    """
    Guards the load. If the lumped masses were wrong, every deflection below
    would be wrong by the same factor and the convergence study would still
    look internally consistent.
    """
    expected = RHO * L * BW * HH
    for lvl in ladder:
        assert abs(lvl['masses'] - expected) < 1.0e-6 * expected, (
            '%r: total mass %.6g, expected %.6g'
            % (lvl['cells'], lvl['masses'], expected))


def test_static_solves_converged(ladder):
    """The deflections mean nothing unless the residual is actually small."""
    for lvl in ladder:
        assert lvl['resid'] < 0.02, (
            '%r: relative force residual %.3g after %d iterations'
            % (lvl['cells'], lvl['resid'], lvl['iters']))


def test_coarse_mesh_is_far_too_stiff(ladder):
    """
    The expected failure of linear tetrahedra in bending, stated explicitly so
    the number is not mistaken for a defect later. One element through the
    thickness gives roughly an eighth of the correct deflection.
    """
    ratio = ladder[0]['ratio']
    assert ratio < 0.2, 'coarsest level should be very stiff, got %.4f' % ratio


def test_deflection_converges_toward_euler_bernoulli(ladder):
    """
    The actual verification: refinement must move the deflection monotonically
    toward the analytical value, from below, without overshooting.

    Observed sequence on this ladder: 0.123, 0.247, 0.348, 0.554 of the
    analytical deflection; continuing to 40x4x4 and 60x6x6 gives 0.825 and
    0.910 (see tools/verify_fem.py).
    """
    ratios = [lvl['ratio'] for lvl in ladder]
    for a, b in zip(ratios, ratios[1:]):
        assert b > a, 'deflection ratio not increasing under refinement: %r' % ratios
    assert max(ratios) < 1.05, 'overshoot: linear tets should be too stiff: %r' % ratios
    assert ratios[-1] > 0.45, (
        'finest level %r is further from Euler-Bernoulli than expected'
        % ratios[-1])


def _solve_at(nx, ny, nz, nu, volumetric):
    """
    Cantilever at a chosen Poisson ratio, with the nominal modulus picked so the
    REALISED Young's modulus is the same in every configuration. The analytical
    deflection is then identical across configurations (slender-beam bending
    depends on E, not on nu), so any difference is attributable to the element.
    """
    e_nom = E if volumetric else E * (1.0 + nu)
    mu, e_eff, _nu_eff = fk.effective_constants(e_nom, nu, volumetric)
    lam = fk.lame_lambda(e_nom, nu) if volumetric else 0.0
    assert abs(e_eff - E) < 1.0e-6 * E, 'test setup: realised E drifted'

    verts, tets, vid = fk.grid_mesh(nx, ny, nz, size=(L, BW, HH))
    n = len(verts)
    fixed = np.zeros(n, dtype=np.int32)
    for k in range(nz + 1):
        for j in range(ny + 1):
            fixed[vid(0, j, k)] = 1
    sim = fk.make_sim(verts, tets, e_nom, nu, density=RHO, fixed=fixed,
                      volumetric=volumetric)
    masses = sim._masses.to_numpy()[:n].astype(np.float64)
    fext = np.zeros((n, 3))
    fext[:, 2] = -G * masses
    pos, _it, resid = fk.static_solve(verts, tets, mu, fext, fixed,
                                      tol=1.0e-10, max_iter=3000, lam=lam)
    tip = [vid(nx, j, k) for k in range(nz + 1) for j in range(ny + 1)]
    return (-float(np.mean(pos[tip, 2] - verts[tip, 2])) / analytic_tip(), resid)


def test_volumetric_term_is_inert_at_zero_poisson_ratio():
    """
    Consistency check on the volumetric term: at nu = 0 the Lame lambda is
    zero, so `volumetric=True` must reproduce the lambda = 0 path exactly, not
    merely closely. Compared at equal realised modulus.
    """
    on, _r1 = _solve_at(20, 2, 2, 0.0, True)
    off, _r2 = _solve_at(20, 2, 2, 0.3, False)
    assert abs(on - off) < 1.0e-3 * off, (
        'volumetric=True at nu=0 gave %.6f, lambda = 0 path gave %.6f'
        % (on, off))


def test_volumetric_locking():
    """
    What enabling the volumetric term costs in accuracy, measured rather than assumed.

    Linear tetrahedra cannot represent a near-isochoric deformation: the
    constant-strain field inside an element leaves too few ways to deform at
    constant volume, so as nu approaches 0.5 the mesh becomes artificially
    rigid. This is classical volumetric locking and the fix is a mixed or
    stabilised formulation, not a finer mesh.

    Measured at 40x4x4, all at the same realised Young's modulus, as a fraction
    of the Euler-Bernoulli deflection:

        nu = 0.00   0.812
        nu = 0.30   0.788     (mild, about 3% stiffer)
        nu = 0.45   0.599     (26% stiffer)
        nu = 0.49   0.290     (64% stiffer)

    So the term is safe at the moderate Poisson ratios the project has used, and
    unusable at the tissue-like values the application would want, which is
    exactly the trade-off that has to be stated rather than silently chosen.
    """
    base, _ = _solve_at(20, 2, 2, 0.0, True)
    mild, _ = _solve_at(20, 2, 2, 0.3, True)
    tight, _ = _solve_at(20, 2, 2, 0.49, True)

    assert mild > 0.85 * base, (
        'nu=0.3 should lock only mildly: %.4f against %.4f' % (mild, base))
    assert tight < 0.5 * base, (
        'expected severe locking near the incompressible limit: nu=0.49 gave '
        '%.4f against %.4f at nu=0' % (tight, base))


def test_float32_cannot_resolve_this_equilibrium(ladder):
    """
    Records the limitation that forced the float64 solve, as a measurement.

    At the float64 equilibrium the GPU force kernel reports a residual
    comparable to the applied load, because the nodal force is a large
    cancellation and float32 noise survives it. This is not a bug in the
    kernel; it is the precision of the arithmetic against the smallness of the
    quantity being resolved. It does bound how accurately any quasi-static
    quantity exported from this simulator can be trusted.
    """
    nx, ny, nz = LADDER[-1]
    mu, _e, _n = fk.effective_constants(E, NU)
    verts, tets, vid = fk.grid_mesh(nx, ny, nz, size=(L, BW, HH))
    n = len(verts)
    fixed = np.zeros(n, dtype=np.int32)
    for k in range(nz + 1):
        for j in range(ny + 1):
            fixed[vid(0, j, k)] = 1
    sim = fk.make_sim(verts, tets, E, NU, density=RHO, fixed=fixed)
    masses = sim._masses.to_numpy()[:n].astype(np.float64)
    fext = np.zeros((n, 3))
    fext[:, 2] = -G * masses
    pos, _it, resid64 = fk.static_solve(verts, tets, mu, fext, fixed,
                                        tol=1.0e-10, max_iter=4000)

    f32 = fk.elastic_forces(sim, pos.astype(np.float32))
    f32[:, 2] += -G * masses
    free = fixed == 0
    rel32 = float(np.linalg.norm(f32[free]) / np.linalg.norm(fext[free]))

    assert resid64 < 0.02, 'float64 reference did not converge: %.3g' % resid64
    assert rel32 > 10.0 * resid64, (
        'float32 residual %.3g is not clearly worse than float64 %.3g; the '
        'precision limitation documented here may no longer hold'
        % (rel32, resid64))
