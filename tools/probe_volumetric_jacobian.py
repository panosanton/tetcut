"""
Does the implicit solver's Jacobian describe the volumetric force it applies?

MEASUREMENT ONLY. Changes nothing, fixes nothing.

Why. Enabling the volumetric term makes the mesh twitch locally where it is
loaded, from about nu = 0.4 upward. That is an overshoot oscillation, not the
volumetric locking the cantilever sweep measured, so something else is going
on.

The suspicion, from reading `_matmul`, whose own comment says it: the Jacobian
holds the rotation at R = I.

    force     P_vol = lam * (tr(R^T F) - 3) * R      <- the real R
    Jacobian  dP_vol = lam * tr(dF) * I              <- R replaced by I

For the shear term that substitution is the documented corotational
approximation and its cost is bounded. For the volumetric term the cost scales
with lam, and

    lam / mu = 2 nu / (1 - 2 nu)

which is 1.5 at nu = 0.3 but 49 at nu = 0.49. So above roughly nu = 0.4 the
badly linearised term is the dominant one, the implicit step is solving a
system that does not describe the forces being applied, and it overshoots.

What this measures. The true tangent by central differences on femkit's f64
reference force (same force model, no GPU noise), against the Jacobian the
solver actually uses, for the same perturbation direction. Reported as a
relative error, swept over nu, in two configurations:

    stretch only   R is almost the identity, so the substitution is nearly
                   free. This is the control.
    rotated        R is far from the identity. If the error explodes here and
                   not in the control, the rotation substitution is the cause
                   rather than lam being large on its own.

Run:  python tools/probe_volumetric_jacobian.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tests'))
import femkit as fk  # noqa: E402

E = 3.5714e4           # the delivered realised modulus
NUS = (0.0, 0.3, 0.4, 0.45, 0.49)
ANGLE_DEG = 30.0
STRETCH = 1.02
EPS = 1.0e-6           # central-difference step, in f64 so this is safe


def tangent_error(rest, tets, deformed, mu, lam, p):
    """Relative difference between the true tangent at `deformed` and the
    solver's rest-shape, R = I Jacobian, along direction `p`."""
    n = len(rest)
    P = p.reshape(n, 3)
    f_plus = fk.reference_forces_vec(rest, tets, deformed + EPS * P, mu, lam)
    f_minus = fk.reference_forces_vec(rest, tets, deformed - EPS * P, mu, lam)
    true_col = (f_plus - f_minus).reshape(-1) / (2.0 * EPS)

    J = fk.assemble_stiffness(rest, tets, mu, lam)
    approx_col = J @ p

    denom = np.linalg.norm(true_col)
    if denom == 0.0:
        return float('nan'), 0.0, 0.0
    return (float(np.linalg.norm(true_col - approx_col) / denom),
            denom, float(np.linalg.norm(approx_col)))


def main():
    verts, tets, _ = fk.grid_mesh(6, 2, 2, size=(1.0, 0.2, 0.2))
    rest = verts.astype(np.float64)
    rng = np.random.default_rng(0)
    p = rng.standard_normal(3 * len(rest))
    p /= np.linalg.norm(p)

    Q = fk.rotation_matrix((0.0, 1.0, 0.0), np.deg2rad(ANGLE_DEG))
    S = np.diag([STRETCH, 1.0, 1.0])
    configs = (
        ('stretch only (control, R ~ I)', fk.apply_affine(rest, S)),
        ('rotated %g deg + stretch' % ANGLE_DEG, fk.apply_affine(rest, Q @ S)),
    )

    print('mesh %d verts / %d tets,  E = %.4g,  central-difference eps = %g'
          % (len(rest), len(tets), E, EPS))
    print('relative error of the solver Jacobian against the true tangent\n')
    print('%-32s %6s %8s %12s' % ('configuration', 'nu', 'lam/mu', 'rel error'))
    print('-' * 62)

    for label, deformed in configs:
        for nu in NUS:
            mu, _, _ = fk.effective_constants(E, nu)
            lam = fk.lame_lambda(E, nu)
            ratio = (lam / mu) if mu else float('nan')
            err, _, _ = tangent_error(rest, tets,
                                      deformed.astype(np.float64),
                                      mu, lam, p)
            print('%-32s %6.2f %8.1f %11.1f%%'
                  % (label, nu, ratio, 100.0 * err))
            label = ''
        print()

    print('Reading it. If the control stays flat while the rotated row climbs '
          'with nu,\nthe cause is substituting I for R in a term whose weight '
          'grows as nu -> 0.5,\nnot lam being large by itself.')


if __name__ == '__main__':
    main()
