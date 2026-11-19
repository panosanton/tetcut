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

Both are probed through the real GPU operator, not a numpy stand-in: K p is
recovered from the matrix-free product as (M p - A p) / dt^2.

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


def _build(verts, tets, deformed, corot):
    sim = fk.make_sim(verts, tets, young_modulus=E, poisson_ratio=NU,
                      volumetric=True, corotational_tangent=corot)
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
    )

    print('%d verts / %d tets, nu = %.2f volumetric, dt = %g\n'
          % (len(verts), len(tets), NU, DT))

    # TWO simulators for the whole run, not two per state. _matmul takes
    # ti.template() arguments, so each simulator instance is a separate
    # template instantiation and recompiles the kernel -- which is now large
    # enough that ten of them take longer than the measurement. States are
    # swapped by reloading positions into the same pair.
    print('  building and compiling (two kernels) ...', flush=True)
    sa = _build(verts, tets, rest, False)
    sb = _build(verts, tets, rest, True)

    rows = []
    for name, x in states:
        print('  measuring %-22s ...' % name, flush=True)
        xa = np.ascontiguousarray(x, dtype=np.float64)
        _load(sa, xa)
        _load(sb, xa)
        sb._cache_tangent(sb._n_tets)
        rows.append((name,
                     tangent_error(sa, verts, tets, xa),
                     tangent_error(sb, verts, tets, xa),
                     worst_quadratic_form(sa, len(verts)),
                     worst_quadratic_form(sb, len(verts))))

    print('TANGENT ACCURACY against a central-difference tangent of the force')
    print('%-24s %14s %14s' % ('state', 'default', 'corotational'))
    print('-' * 56)
    for n_, a, b, _, _ in rows:
        print('%-24s %13.2f%% %13.2f%%' % (n_, 100 * a, 100 * b))

    print('\nDEFINITENESS, smallest p^T A p over 24 directions'
          ' (must stay POSITIVE)')
    print('%-24s %16s %16s' % ('state', 'default', 'corotational'))
    print('-' * 60)
    bad = [n_ for n_, _, _, _, d in rows if d <= 0]
    for n_, _, _, c, d in rows:
        print('%-24s %16.6g %16.6g%s'
              % (n_, c, d, '   <-- INDEFINITE' if d <= 0 else ''), flush=True)

    print()
    if bad:
        print('A is indefinite with the corotational tangent at: %s'
              % ', '.join(bad))
        print('CG is not a valid solver there. The fix needs a positive')
        print('semi-definite projection, or a different Krylov method.')
    else:
        print('A stayed positive definite everywhere tested, so CG remains')
        print('valid and the Section 7.7 argument still holds.')


if __name__ == '__main__':
    main()
