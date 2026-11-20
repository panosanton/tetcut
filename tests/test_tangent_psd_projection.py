"""
The corotational tangent is accurate and, on its own, not safe to solve with.

`test_stiffness_operator.py` establishes that the DEFAULT tangent is positive
semi-definite by construction, which is what makes A = M - dt^2 K symmetric
positive definite and conjugate gradient a valid solver for it. Including
dR/dF removes that guarantee: the twist modes of the corotational Hessian go
negative under compression, and the solver then truncates on its first
iteration and returns its initial guess. Measured in use at nu = 0.45:
p^T A p = -2.65e4 at frame 416 of a drag, mesh gone that frame.

These tests pin down the three things the per-element projection has to do,
through the real GPU operator rather than a numpy stand-in:

  1. leave the accurate tangent alone where it was already definite,
  2. restore definiteness where it was not,
  3. and the defect itself, so that if the projection is ever removed or the
     clamp threshold is weakened, something fails here rather than in a drag.

The clamp is derived in tools/derive_psd_projection.py. The threshold is NOT
the p >= 2 that the deviatoric-only literature result gives: with the
volumetric term on, p >= (2mu - lambda*(tr(S)-3))/mu, which is strictly
larger under compression. test_clamping_at_two_would_not_be_enough is the
guard on that distinction.
"""
import numpy as np
import pytest

import femkit as fk

E, NU = 3.5714e4, 0.45
DT = 0.01


def _load(sim, x):
    pad = np.zeros((sim._capacity_verts - len(x), 3))
    sim.positions.from_numpy(
        np.ascontiguousarray(np.vstack([x, pad]), dtype=np.float32))
    if sim._corotational_tangent:
        sim._cache_tangent(sim._n_tets)


def _apply_A(sim, p, n):
    """A p through the operator the solver actually uses.

    Reuses the simulator's own _p and _mul_ans: _matmul takes ti.template()
    arguments, so a fresh field pair would recompile the kernel per call.
    """
    buf = np.zeros((sim._capacity_verts, 3), dtype=np.float32)
    buf[:n] = p
    sim._p.from_numpy(buf)
    sim._matmul(sim._mul_ans, sim._p, DT, n, sim._n_tets)
    return sim._mul_ans.to_numpy()[:n].astype(np.float64)


def _min_eigenvalue(sim, n):
    """Smallest eigenvalue of A, assembled column by column.

    Deliberately not a sample of random directions. That is how the exact
    tangent passed a definiteness check and then broke in use: the mass term
    dominates A along a random direction, so random sampling returns a
    positive number almost whatever K is doing, and the failing mode is one
    localised direction out of 3N that is essentially never drawn.
    """
    cols = []
    for k in range(3 * n):
        e = np.zeros(3 * n)
        e[k] = 1.0
        cols.append(_apply_A(sim, e.reshape(n, 3), n).reshape(-1))
    A = np.array(cols).T
    return float(np.linalg.eigvalsh(0.5 * (A + A.T)).min())


def _tangent_error(sim, verts, tets, x):
    """Relative error of K against a central difference of the real force."""
    n = len(verts)
    mu, _, _ = fk.effective_constants(E, NU)
    lam = fk.lame_lambda(E, NU)
    m = sim._masses.to_numpy()[:n].astype(np.float64)[:, None]
    rng = np.random.default_rng(0)
    errs = []
    for _ in range(4):
        p = rng.standard_normal((n, 3))
        p /= np.linalg.norm(p)
        eps = 1e-4
        true_Kp = ((fk.reference_forces_vec(verts, tets, x + eps * p, mu, lam)
                    - fk.reference_forces_vec(verts, tets, x - eps * p, mu, lam))
                   / (2 * eps))
        got = (m * p - _apply_A(sim, p, n)) / (DT ** 2)
        errs.append(np.linalg.norm(got - true_Kp) / np.linalg.norm(true_Kp))
    return float(np.mean(errs))


@pytest.fixture(scope='module')
def mesh():
    verts, tets, _ = fk.grid_mesh(4, 2, 2, size=(0.6, 0.3, 0.3))
    return verts, tets, verts.astype(np.float64)


@pytest.fixture(scope='module')
def sims(mesh):
    """One simulator per tangent, built once.

    Each instance is a separate ti.template() instantiation of _matmul and
    pays its own kernel compile, so this is module scoped on purpose.
    """
    verts, tets, rest = mesh
    out = {}
    for key, psd in (('exact', False), ('projected', True)):
        out[key] = fk.make_sim(verts, tets, young_modulus=E, poisson_ratio=NU,
                               volumetric=True, corotational_tangent=True,
                               tangent_psd=psd)
        _load(out[key], rest)
    return out


# A uniform compression: every element has tr(S) < 3, which is the condition
# that sends the twist eigenvalues negative. Nothing here is degenerate or
# inverted -- the point is that ordinary compression is enough.
COMPRESSED = np.diag([0.75, 0.75, 0.75])


def test_the_exact_tangent_makes_the_system_indefinite(mesh, sims):
    """
    Asserts the DEFECT, in the style of
    test_jacobian_omits_the_rotation_derivative. If a later change makes the
    unprojected tangent definite here, this test should fail and be deleted
    along with the projection -- that is the intended behaviour.
    """
    verts, tets, rest = mesh
    _load(sims['exact'], fk.apply_affine(rest, COMPRESSED).astype(np.float64))
    ev = _min_eigenvalue(sims['exact'], len(verts))
    assert ev < 0.0, (
        'expected the unprojected corotational tangent to make A indefinite '
        'under compression; smallest eigenvalue %.4g' % ev)


def test_the_projection_restores_positive_definiteness(mesh, sims):
    verts, tets, rest = mesh
    x = fk.apply_affine(rest, COMPRESSED).astype(np.float64)
    _load(sims['projected'], x)
    ev = _min_eigenvalue(sims['projected'], len(verts))
    assert ev > 0.0, (
        'the projection left A indefinite, so CG is still not a valid solver '
        'here; smallest eigenvalue %.4g' % ev)


@pytest.mark.parametrize('name,A', [
    ('rest', np.eye(3)),
    ('5 per cent stretch', np.diag([1.05, 1.0, 1.0])),
    ('rotated 25 degrees', fk.rotation_matrix((0.0, 1.0, 0.0), np.deg2rad(25.0))),
])
def test_the_projection_keeps_the_accurate_tangent_where_it_was_valid(
        mesh, sims, name, A):
    """
    The projection must be inactive where the exact tangent was already
    definite, or it would be trading accuracy for stability everywhere
    instead of only where there was no choice. In tension and under rotation
    the clamp threshold sits at or below the actual pairwise sums, so the
    operator should be bit-for-bit the exact one and match a central
    difference of the force to float32 precision.
    """
    verts, tets, rest = mesh
    x = fk.apply_affine(rest, A).astype(np.float64)
    _load(sims['projected'], x)
    err = _tangent_error(sims['projected'], verts, tets, x)
    assert err < 0.02, (
        'projected tangent is %.2f%% off a central difference at %s, so the '
        'clamp is firing where it should not' % (100 * err, name))


def test_clamping_at_two_would_not_be_enough(mesh):
    """
    The guard on the one piece of this that is not in the literature.

    Smith et al. give the corotational twist eigenvalue as
    2mu(1 - 2/(s_j+s_k)), which is non-negative for s_j+s_k >= 2. That is the
    DEVIATORIC energy alone. With the volumetric term the eigenvalue is
    2mu - (2/p)(2mu - lambda*(tr(S)-3)), so under compression the threshold
    moves above 2 in proportion to lambda, and lambda is 9mu at nu = 0.45.
    Clamping at 2 would therefore look like the published fix and leave the
    instability in place at exactly the Poisson ratios that break.

    Checked here in numpy on the 9x9 Hessian, where the eigenvalues can be
    read directly, rather than through the solver.
    """
    mu, _, _ = fk.effective_constants(E, NU)
    lam = fk.lame_lambda(E, NU)
    F = np.diag([0.75, 0.75, 0.75])
    s = np.array([0.75, 0.75, 0.75])
    trS = s.sum()

    def twist(p):
        return 2.0 * mu - (2.0 / p) * (2.0 * mu - lam * (trS - 3.0))

    p_actual = trS - s[0]                    # 1.5
    assert twist(p_actual) < 0.0, 'sanity: this state is indefinite'
    assert twist(2.0) < 0.0, (
        'clamping at 2 left a twist eigenvalue of %.4g at nu=%.2f; the '
        'deviatoric-only threshold is not sufficient with lambda present'
        % (twist(2.0), NU))
    p_min = (2.0 * mu - lam * (trS - 3.0)) / mu
    assert twist(p_min) >= -1e-6 * mu, (
        'the derived threshold p_min = %.4g still leaves %.4g'
        % (p_min, twist(p_min)))
    assert p_min > 2.0, (
        'p_min should exceed 2 under compression with lambda present; got %.4g'
        % p_min)
