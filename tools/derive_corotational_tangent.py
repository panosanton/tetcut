"""Derive and check the corotational tangent in numpy, before any Taichi.

The Jacobian the solver uses drops dR/dF. The correct term comes from
differentiating F = R S:

    dF        = dR S + R dS
    R^T dF    = Omega S + dS          with Omega = R^T dR, skew
    antisym:    Omega S + S Omega     = R^T dF - dF^T R

and for skew [w]x and symmetric S there is the identity

    [w]x S + S [w]x = [ (tr(S) I - S) w ]x

so w solves a 3x3 symmetric system whose matrix depends only on S, i.e. only
on the element and not on the perturbation direction. That is the part that
makes this affordable: (tr(S) I - S)^-1 is formed ONCE per element per step
and reused for all twelve directions.

    (tr(S) I - S) w = axial(R^T dF - dF^T R),     dR = R [w]x

Checked here against a central-difference tangent of the actual force.

Run:  python tools/derive_corotational_tangent.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tests'))
import femkit as fk  # noqa: E402

MU, LA = 12315.0, 110837.0      # E = 3.5714e4 at nu = 0.45


def polar(F):
    U, s, Vt = np.linalg.svd(F)
    # proper rotation, the convention Taichi's decomposition uses
    if np.linalg.det(U @ Vt) < 0:
        U[:, np.argmin(s)] *= -1
        s[np.argmin(s)] *= -1
    R = U @ Vt
    return R, R.T @ F


def axial(A):
    """Standard axial vector: for A = skew(w) this returns w, not 2w.

    The halving is not cosmetic. Without it dR comes out exactly twice too
    large, and overshooting the correction by 2x leaves the error norm
    IDENTICAL to applying no correction at all, so the bug reads as "the term
    does nothing" rather than as a wrong answer."""
    return 0.5 * np.array([A[2, 1] - A[1, 2],
                           A[0, 2] - A[2, 0],
                           A[1, 0] - A[0, 1]])


def skew(w):
    return np.array([[0.0, -w[2], w[1]],
                     [w[2], 0.0, -w[0]],
                     [-w[1], w[0], 0.0]])


def stress(F, lam):
    R, S = polar(F)
    P = 2.0 * MU * (F - R)
    if lam:
        P = P + lam * (np.trace(R.T @ F) - 3.0) * R
    return P


def dstress_current(F, dF, lam):
    """What the solver uses now: R held at the identity, rest shape only."""
    dP = 2.0 * MU * dF
    if lam:
        dP = dP + lam * np.trace(dF) * np.eye(3)
    return dP


def dstress_corotational(F, dF, lam, floor=1e-4):
    """With dR/dF. `floor` guards the 3x3 solve: its eigenvalues are the
    PAIRWISE SUMS of singular values, so it goes singular when two of them
    sum to zero, which can happen once an element inverts. Falling back to
    dR = 0 there recovers exactly the current behaviour, which is a safe
    degradation rather than a wrong answer."""
    R, S = polar(F)
    M = np.trace(S) * np.eye(3) - S
    if abs(np.linalg.det(M)) < floor * max(1.0, abs(np.trace(S)) ** 3):
        dR = np.zeros((3, 3))
    else:
        w = np.linalg.solve(M, axial(R.T @ dF - dF.T @ R))
        dR = R @ skew(w)
    dP = 2.0 * MU * (dF - dR)
    if lam:
        dP = (dP + lam * (np.trace(dR.T @ F) + np.trace(R.T @ dF)) * R
              + lam * (np.trace(R.T @ F) - 3.0) * dR)
    return dP


def true_tangent(F, dF, lam, eps=1e-6):
    return (stress(F + eps * dF, lam) - stress(F - eps * dF, lam)) / (2 * eps)


def main():
    rng = np.random.default_rng(0)
    for lam, lab in ((0.0, 'shear only (nu = 0)'), (LA, 'with volumetric')):
        print('--- %s ---' % lab)
        print('%-28s %14s %14s' % ('configuration', 'current err', 'with dR/dF'))
        for name, A in (
                ('small strain', np.eye(3) + 0.01 * rng.standard_normal((3, 3))),
                ('rotation 30 deg', fk.rotation_matrix((0, 1, 0), np.pi / 6)),
                ('rotation + stretch',
                 fk.rotation_matrix((0, 1, 0), np.pi / 6) @ np.diag([1.2, 1, 1])),
                ('large shear', np.eye(3) + 0.3 * rng.standard_normal((3, 3))),
        ):
            F = np.asarray(A, dtype=np.float64)
            errs = [[], []]
            for _ in range(12):
                dF = rng.standard_normal((3, 3))
                dF /= np.linalg.norm(dF)
                t = true_tangent(F, dF, lam)
                n = np.linalg.norm(t)
                errs[0].append(np.linalg.norm(dstress_current(F, dF, lam) - t) / n)
                errs[1].append(np.linalg.norm(dstress_corotational(F, dF, lam) - t) / n)
            print('%-28s %13.2f%% %13.2f%%'
                  % (name, 100 * np.mean(errs[0]), 100 * np.mean(errs[1])))
        print()


if __name__ == '__main__':
    main()
