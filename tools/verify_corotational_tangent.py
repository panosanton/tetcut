"""Does the corotational tangent work in the SOLVER, and is CG still valid?

Two questions, and the second can veto the first.

1. ACCURACY. The operator applied to a displacement direction should match a
   central-difference tangent of the actual force. The default tangent is 66
   to 103 per cent wrong once elements rotate; this should be near zero.

2. DEFINITENESS. The default tangent is deliberately positive semi-definite,
   which is what makes A = M - dt^2 K symmetric positive definite and
   conjugate gradient a valid solver for it. Section 7.7 leans on that: an
   indefinite p^T A p "cannot come from the model". The true corotational
   tangent carries NO such guarantee, so if it turns indefinite, CG can break
   down in a way it previously could not, and this fix would trade one
   instability for another.

It did. So three operators are compared, not two:

    default       dR dropped, rotation held at the rest shape.
    exact         dR included. Accurate and NOT safe to solve with.
    projected     dR included, then projected per element onto the positive
                  semi-definite cone (tools/derive_psd_projection.py derives
                  the clamp). Should be accurate where the exact one was
                  definite and merely safe where it was not.

All three are probed through the real GPU operator, not a numpy stand-in: K p
is recovered from the matrix-free product as (M p - A p) / dt^2.

Run:  python tools/verify_corotational_tangent.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tests'))
import femkit as fk  # noqa: E402

E, NU = 3.5714e4, 0.45
DT = 0.01


def _load(sim, deformed):
    pad = np.zeros((sim._capacity_verts - len(deformed), 3))
    sim.positions.from_numpy(
        np.ascontiguousarray(np.vstack([deformed, pad]), dtype=np.float32))


def _build(verts, tets, deformed, corot, psd=True):
    sim = fk.make_sim(verts, tets, young_modulus=E, poisson_ratio=NU,
                      volumetric=True, corotational_tangent=corot,
                      tangent_psd=psd)
    _load(sim, deformed)
    if corot:
        sim._cache_tangent(sim._n_tets)
    return sim


def apply_A(sim, p, n):
    """A p through the real matrix-free operator.

    Reuses the simulator's OWN _p and _mul_ans fields rather than allocating
    new ones. _matmul takes ti.template() arguments, and Taichi recompiles
    the kernel for every distinct field object passed to a template
    parameter. Allocating a fresh pair per call recompiled a large kernel
    several hundred times and ran for 50 minutes without producing a line.
    These two are the fields _cg already passes, so the kernel is compiled
    once and reused.
    """
    buf = np.zeros((sim._capacity_verts, 3), dtype=np.float32)
    buf[:n] = p
    sim._p.from_numpy(buf)
    sim._matmul(sim._mul_ans, sim._p, DT, n, sim._n_tets)
    return sim._mul_ans.to_numpy()[:n].astype(np.float64)


def tangent_error(sim, verts, tets, deformed, dirs=6, seed=0):
    """K p from the matrix-free operator: A = M - dt^2 K, so K = (M - A)/dt^2."""
    n = len(verts)
    mu, _, _ = fk.effective_constants(E, NU)
    lam = fk.lame_lambda(E, NU)
    m = sim._masses.to_numpy()[:n].astype(np.float64)[:, None]
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(dirs):
        p = rng.standard_normal((n, 3))
        p /= np.linalg.norm(p)
        eps = 1e-4
        fp = fk.reference_forces_vec(verts, tets, deformed + eps * p, mu, lam)
        fm = fk.reference_forces_vec(verts, tets, deformed - eps * p, mu, lam)
        true_Kp = (fp - fm) / (2 * eps)
        got = (m * p - apply_A(sim, p, n)) / (DT ** 2)
        errs.append(np.linalg.norm(got - true_Kp) / np.linalg.norm(true_Kp))
    return float(np.mean(errs))


def worst_quadratic_form(sim, n, trials=24, seed=1):
    """Smallest p^T A p over random directions. Must stay POSITIVE."""
    rng = np.random.default_rng(seed)
    worst = np.inf
    for _ in range(trials):
        p = rng.standard_normal((n, 3))
        p /= np.linalg.norm(p)
        worst = min(worst, float((p * apply_A(sim, p, n)).sum()))
    return worst


def smallest_eigenvalue(sim, n):
    """Smallest eigenvalue of A, by assembling it column by column.

    This replaces a sample of 24 random directions, which is how the exact
    tangent passed this check in the first place and then broke in use. The
    mass term dominates A along a random direction, so random sampling finds
    a positive number almost whatever K is doing; the failing direction is
    one localised mode out of 162 and is essentially never drawn. The mesh
    here is small enough to assemble A in full and diagonalise it, which
    answers the question instead of sampling it.
    """
    cols = []
    for k in range(3 * n):
        e = np.zeros(3 * n)
        e[k] = 1.0
        cols.append(apply_A(sim, e.reshape(n, 3), n).reshape(-1))
    A = np.array(cols).T
    A = 0.5 * (A + A.T)
    return float(np.linalg.eigvalsh(A).min())


def main():
    verts, tets, _ = fk.grid_mesh(6, 3, 3, size=(1.0, 0.4, 0.4))
    rest = verts.astype(np.float64)
    Q = fk.rotation_matrix((0.0, 1.0, 0.0), np.deg2rad(25.0))

    states = (
        ('rest', rest),
        ('5% stretch', fk.apply_affine(rest, np.diag([1.05, 1.0, 1.0]))),
        ('rotated 25 deg', fk.apply_affine(rest, Q)),
        ('rotated + stretched', fk.apply_affine(rest, Q @ np.diag([1.15, 1, 1]))),
        ('squashed to 40%', fk.apply_affine(rest, np.diag([1.0, 1.0, 0.4]))),
        ('squashed to 70%', fk.apply_affine(rest, np.diag([1.0, 1.0, 0.7]))),
        ('compressed 25% all', fk.apply_affine(rest, np.diag([0.75, 0.75, 0.75]))),
    )

    print('%d verts / %d tets, nu = %.2f volumetric, dt = %g\n'
          % (len(verts), len(tets), NU, DT))

    # THREE simulators for the whole run, not three per state. _matmul takes
    # ti.template() arguments, so each simulator instance is a separate
    # template instantiation and recompiles the kernel -- which is now large
    # enough that ten of them take longer than the measurement. States are
    # swapped by reloading positions into the same three.
    print('  building and compiling (three kernels) ...', flush=True)
    sims = (('default',   _build(verts, tets, rest, False)),
            ('exact',     _build(verts, tets, rest, True, psd=False)),
            ('projected', _build(verts, tets, rest, True, psd=True)))

    rows = []
    for name, x in states:
        print('  measuring %-22s ...' % name, flush=True)
        xa = np.ascontiguousarray(x, dtype=np.float64)
        errs, eigs = [], []
        for _, sim in sims:
            _load(sim, xa)
            if sim._corotational_tangent:
                sim._cache_tangent(sim._n_tets)
            errs.append(tangent_error(sim, verts, tets, xa))
            eigs.append(smallest_eigenvalue(sim, len(verts)))
        rows.append((name, errs, eigs))

    print('\nTANGENT ACCURACY against a central-difference tangent of the force')
    print('%-22s %12s %12s %12s'
          % ('state', 'default', 'exact', 'projected'))
    print('-' * 62)
    for n_, errs, _ in rows:
        print('%-22s %11.2f%% %11.2f%% %11.2f%%'
              % (n_, 100 * errs[0], 100 * errs[1], 100 * errs[2]))

    print('\nDEFINITENESS, smallest eigenvalue of the assembled A'
          ' (must stay POSITIVE)')
    print('%-22s %12s %12s %12s'
          % ('state', 'default', 'exact', 'projected'))
    print('-' * 62)
    for n_, _, eigs in rows:
        flag = ''
        if eigs[1] <= 0 and eigs[2] > 0:
            flag = '   exact indefinite, projection holds'
        elif eigs[2] <= 0:
            flag = '   <-- PROJECTION FAILED'
        print('%-22s %12.5g %12.5g %12.5g%s'
              % (n_, eigs[0], eigs[1], eigs[2], flag), flush=True)

    broke = [n_ for n_, _, e in rows if e[1] <= 0]
    left = [n_ for n_, _, e in rows if e[2] <= 0]
    print()
    if left:
        print('The projection left A indefinite at: %s' % ', '.join(left))
        print('CG is not a valid solver there and this is not a fix.')
    elif broke:
        print('A is indefinite with the EXACT tangent at: %s' % ', '.join(broke))
        print('The projection restored positive definiteness at every one of')
        print('them, so CG is a valid solver again and the Section 7.7')
        print('argument holds with the accurate tangent in place.')
    else:
        print('A stayed positive definite everywhere tested. Note that this')
        print('says nothing until a state that breaks the exact tangent is')
        print('among those tested -- add a more compressed one if not.')


if __name__ == '__main__':
    main()
