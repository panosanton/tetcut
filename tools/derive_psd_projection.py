"""Where do the negative eigenvalues come from, and what clamp removes them?

The exact corotational tangent was measured to make A = M - dt^2 K indefinite
(p^T A p = -2.65e4), which breaks conjugate gradient. The published remedy is
a per-element positive semi-definite projection. Before changing the kernel,
this pins down the arithmetic on a single deformation gradient, where the
whole 9x9 Hessian can be built by finite differences and looked at directly.

What it establishes:

  1. The 9x9 Hessian dP/dF has the eigenstructure of Smith et al. (2019):
     three scaling modes, three flip modes at 2mu, and three TWIST modes
     carrying all of the negativity. The analytic set is reproduced exactly.

  2. The twist eigenvalue is NOT 2mu(1 - 2/p) once the volumetric term is on.
     That is the deviatoric energy alone. With lambda present it is

         2mu - (2/p) * (2mu - lambda*(I1 - 3)),        p = s_j + s_k

     so the threshold is not p = 2 but p = (2mu - lambda*(I1-3))/mu, which
     under compression (I1 < 3) is LARGER than 2. Clamping at 2, which is
     what the literature's deviatoric result suggests, leaves negative
     eigenvalues behind at exactly the Poisson ratios that break.

  3. M = tr(S)I - S has those same twist modes as eigenvectors, with the
     pairwise sums p as its eigenvalues, so clamping its eigenvalues from
     below reproduces the full analytic eigen-projection exactly -- no 9x9
     eigendecomposition in the kernel, one scalar max() inside an inverse
     that is already being formed.

  4. The projection keeps the exact tangent where the exact tangent was
     already valid, and degrades toward the default (dR = 0) tangent only
     where it was indefinite.

Run:  python tools/derive_psd_projection.py
"""
import numpy as np

MU = 1.0
P_FLOOR = 1.0


def svd_signed(F):
    """The decomposition Taichi's ti.svd returns: proper rotations, sign of
    det(F) absorbed into the smallest singular value (verified in
    tools/probe_taichi_svd.py)."""
    U, s, Vt = np.linalg.svd(F)
    U = U.copy()
    V = Vt.T.copy()
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1.0
        s[2] *= -1.0
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1.0
        s[2] *= -1.0
    return U, s, V


def piola(F, mu, la):
    U, s, V = svd_signed(F)
    R = U @ V.T
    P = 2.0 * mu * (F - R)
    if la != 0.0:
        P += la * (s.sum() - 3.0) * R
    return P


def hessian_fd(F, mu, la, eps=1e-6):
    """dP/dF as a 9x9, by central differences of the real stress."""
    H = np.zeros((9, 9))
    for k in range(9):
        d = np.zeros(9)
        d[k] = eps
        d = d.reshape(3, 3)
        H[:, k] = ((piola(F + d, mu, la) - piola(F - d, mu, la))
                   / (2.0 * eps)).reshape(9)
    return 0.5 * (H + H.T)


def p_threshold(trS, mu, la):
    """Lower bound on p = s_j + s_k that makes every twist mode non-negative.

    K = 2mu - lambda*(I1-3) is the coefficient the twist eigenvalue carries,
    eigenvalue = 2mu - (2/p)K.
      K > 0:  non-negative requires p >= K/mu.
      K <= 0: any p > 0 is already positive, but a near-zero p makes the
              inverse explode, so a floor is kept regardless.
    """
    K = 2.0 * mu - la * (trS - 3.0)
    return max(K / mu, P_FLOOR)


def minv(F, mu, la, mode):
    """mode: 'exact' = M.inverse(); 'two' = clamp at 2; 'proj' = the rule."""
    _, s, V = svd_signed(F)
    trS = s.sum()
    if mode == 'exact':
        M = trS * np.eye(3) - V @ np.diag(s) @ V.T
        return np.linalg.inv(M)
    lo = 2.0 if mode == 'two' else p_threshold(trS, mu, la)
    return sum((1.0 / max(trS - s[i], lo)) * np.outer(V[:, i], V[:, i])
               for i in range(3))


def hessian_code(F, mu, la, mode='exact'):
    """dP/dF exactly as the kernel forms it. mode='none' drops dR entirely,
    which is the default (shipped) tangent."""
    U, s, V = svd_signed(F)
    R = U @ V.T
    trS = s.sum()
    Mi = np.zeros((3, 3)) if mode == 'none' else minv(F, mu, la, mode)
    H = np.zeros((9, 9))
    for k in range(9):
        dF = np.zeros(9)
        dF[k] = 1.0
        dF = dF.reshape(3, 3)
        RdF = R.T @ dF
        Ax = RdF - RdF.T
        om = Mi @ np.array([Ax[2, 1], Ax[0, 2], Ax[1, 0]])
        dR = R @ np.array([[0.0, -om[2], om[1]],
                           [om[2], 0.0, -om[0]],
                           [-om[1], om[0], 0.0]])
        dP = 2.0 * mu * (dF - dR)
        if la != 0.0:
            dP += la * (np.trace(RdF) * R + (trS - 3.0) * dR)
        H[:, k] = dP.reshape(9)
    return 0.5 * (H + H.T)


def predicted_eigs(F, mu, la):
    _, s, _ = svd_signed(F)
    trS = s.sum()
    scal = np.linalg.eigvalsh(2.0 * mu * np.eye(3) + la * np.ones((3, 3)))
    flip = [2.0 * mu] * 3
    twist = [2.0 * mu - (2.0 / (trS - s[i])) * (2.0 * mu - la * (trS - 3.0))
             for i in range(3)]
    return np.sort(np.concatenate([scal, flip, twist]))


def states(Q):
    return [
        ('rest',                np.eye(3)),
        ('5% stretch',          np.diag([1.05, 1.0, 1.0])),
        ('rotated 25 deg',      Q),
        ('30% stretch',         np.diag([1.3, 1.1, 1.1])),
        ('compressed to 0.8',   np.diag([0.8, 1.0, 1.0])),
        ('compressed to 0.6',   np.diag([0.6, 0.9, 0.9])),
        ('rotated + squashed',  Q @ np.diag([1.0, 1.0, 0.4])),
        ('needle in tension',   Q @ np.diag([3.0, 0.25, 0.25])),
        ('inverted',            Q @ np.diag([1.0, 0.9, -0.5])),
        ('inverted hard',       Q @ np.diag([1.4, 0.8, -1.8])),
    ]


def main():
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 2] *= -1.0

    for label, la in (('0.00 (deviatoric only)', 0.0),
                      ('0.40', 4.0 * MU),
                      ('0.45', 9.0 * MU)):
        print('=' * 78)
        print('nu = %s        mu = %g, lambda = %g' % (label, MU, la))
        print('=' * 78)
        print('%-20s %8s %10s %10s %9s %7s'
              % ('state', 'I1-3', 'min eig', 'analytic', 'kernel', 'p_min'))
        print('-' * 70)
        for name, F in states(Q):
            H = hessian_fd(F, MU, la)
            ev = np.linalg.eigvalsh(H)
            pr = predicted_eigs(F, MU, la)
            err = (np.abs(hessian_code(F, MU, la) - H).max()
                   / max(np.abs(H).max(), 1e-30))
            _, s, _ = svd_signed(F)
            agree = (np.abs(np.sort(ev) - pr).max()
                     / max(np.abs(pr).max(), 1e-30))
            print('%-20s %8.3f %10.4f %10.4f %9.1e %7.3f%s'
                  % (name, s.sum() - 3.0, ev.min(), pr.min(), err,
                     p_threshold(s.sum(), MU, la),
                     '' if agree < 1e-3 else '  <-- ANALYTIC OFF %.1e' % agree))
        print()

        print('  smallest eigenvalue of the tangent, and how much of the')
        print('  exact tangent each variant keeps (error vs the FD Hessian)')
        print('  %-20s %9s %9s %9s %9s %9s'
              % ('state', 'exact', 'clamp 2', 'PROJ', 'proj err', 'dflt err'))
        print('  ' + '-' * 72)
        for name, F in states(Q):
            H = hessian_fd(F, MU, la)
            nrm = max(np.abs(H).max(), 1e-30)
            a = np.linalg.eigvalsh(hessian_code(F, MU, la, 'exact')).min()
            Hb = hessian_code(F, MU, la, 'two')
            Hc = hessian_code(F, MU, la, 'proj')
            Hd = hessian_code(F, MU, la, 'none')
            note = []
            if np.linalg.eigvalsh(Hb).min() < -1e-7:
                note.append('clamp-2 insufficient')
            if np.linalg.eigvalsh(Hc).min() < -1e-7:
                note.append('PROJ INSUFFICIENT')
            print('  %-20s %9.4f %9.4f %9.4f %8.1f%% %8.1f%%  %s'
                  % (name, a, np.linalg.eigvalsh(Hb).min(),
                     np.linalg.eigvalsh(Hc).min(),
                     100 * np.abs(Hc - H).max() / nrm,
                     100 * np.abs(Hd - H).max() / nrm,
                     ', '.join(note)))
        print()

    # The tables above are a handful of chosen states. The claim is that the
    # rule holds for every configuration the solver can reach, inverted and
    # degenerate ones included.
    print('=' * 78)
    print('RANDOMISED SWEEP  (the rule must never leave a negative eigenvalue)')
    print('=' * 78)
    rng = np.random.default_rng(7)
    for la in (0.0, 4.0 * MU, 9.0 * MU, 49.0 * MU):
        worst_proj = np.inf
        worst_two = np.inf
        worst_exact = np.inf
        maxminv = 0.0
        n = 2000
        for _ in range(n):
            scale = rng.choice([0.2, 0.6, 1.0, 1.0, 1.0, 2.0])
            F = np.eye(3) + scale * rng.standard_normal((3, 3))
            if rng.random() < 0.3:
                F[:, rng.integers(3)] *= -1.0
            if abs(np.linalg.det(F)) < 1e-4:
                continue
            H = hessian_fd(F, MU, la)
            worst_exact = min(worst_exact, np.linalg.eigvalsh(H).min()
                              / max(np.abs(H).max(), 1e-30))
            Hb = hessian_code(F, MU, la, 'two')
            Hc = hessian_code(F, MU, la, 'proj')
            worst_two = min(worst_two, np.linalg.eigvalsh(Hb).min()
                            / max(np.abs(Hb).max(), 1e-30))
            worst_proj = min(worst_proj, np.linalg.eigvalsh(Hc).min()
                             / max(np.abs(Hc).max(), 1e-30))
            maxminv = max(maxminv, np.abs(minv(F, MU, la, 'proj')).max())
        print('lambda/mu = %4.0f  over %d random F, 30 per cent inverted:'
              % (la / MU, n))
        print('    min relative eigenvalue    exact %+.3e    clamp-2 %+.3e'
              '    PROJ %+.3e' % (worst_exact, worst_two, worst_proj))
        print('    largest Minv entry under the projection: %.3f' % maxminv)
    print()
    print('P_FLOOR = %g keeps Minv bounded even where the eigenvalue argument'
          % P_FLOOR)
    print('alone would allow a near-zero p, so the dR term cannot blow up.')


if __name__ == '__main__':
    main()
