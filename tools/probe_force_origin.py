"""Walk backwards from the oscillating force to whatever is producing it.

probe_oscillation_anatomy.py established WHICH number oscillates: the elastic
force on a vertex flips sign every frame, at a magnitude of order 1000, while
that vertex moves by 0.09. This probe walks back up the chain that produces
that number and prints every level, so the origin is read off rather than
reasoned about.

The chain, per frame, is short:

    positions
      -> Ds           per element, from its four vertices
      -> F = Ds B     deformation gradient
      -> R, S         polar decomposition, S = R^T F
      -> P            2 mu (F - R)  +  lambda (tr(S) - 3) R
      -> H = -W P B^T scattered to the element's four vertices
      -> force

so a sign flip in the force is born in exactly one of: a few elements rather
than all of them, the shear term, the volumetric term, the scalar tr(S) - 3,
or the rotation R itself.

Everything here is recomputed in NumPy from the same positions and checked
against the GPU force each frame. If the two disagree the decomposition is
meaningless and the probe says so rather than printing a confident table.

Levels printed, per frame, for one tracked vertex:

  total        the force, from the GPU, and from NumPy for agreement
  top element  the incident element contributing most of it
  shear/vol    that element's contribution split into 2mu(F-R) and the
               lambda term, so the dominant one is visible
  tr(S) - 3    the scalar the volumetric term is proportional to
  dR           how far the rotation moved since the previous frame, as
               ||R - R_prev||_F. THE SUSPECT: a rotation that jumps while F
               barely moves would mean the force jump has nothing to do with
               material stiffness and everything to do with the
               decomposition.
  dF           ||F - F_prev||_F for the same element, as the control for dR

Run:  python tools/probe_force_origin.py --nu 0.45
      python tools/probe_force_origin.py --nu 0.3     (the quiet control)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tests'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import femkit as fk  # noqa: E402

from tetcut.meshing import build_tetrahedral  # noqa: E402

E_MOD, DENSITY = 3.5714e4, 1000.0
DT, DAMPING, VMAX, CG_ITERS = 0.01, 1.0, 10.0, 20
K_ACCEL, A_MAX = 200.0, 500.0


def polar(F):
    """The convention ti.polar_decompose uses: a PROPER rotation always, with
    the sign carried in the smallest singular value. Established by
    measurement in probe_polar_inverted.py, not assumed."""
    U, s, Vt = np.linalg.svd(F)
    if np.linalg.det(U @ Vt) < 0:
        k = np.argmin(s)
        U[:, k] *= -1
        s[k] *= -1
    R = U @ Vt
    return R, R.T @ F, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nu', type=float, default=0.45)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--show', type=int, default=16)
    ap.add_argument('--push', type=float, default=8.0)
    args = ap.parse_args()

    from tetcut.assets import models_path
    print('building the bunny ...', flush=True)
    mesh = build_tetrahedral('_bunny_jacobson_tet',
                             models_path() / '_bunny_jacobson.obj',
                             target_faces=15000)
    verts = mesh.vertices.astype(np.float32)
    tets = mesh.tetrahedra.astype(np.int64)
    n_v, n_t = len(verts), len(tets)

    y = verts[:, 1]
    fixed = (y < y.min() + (y.max() - y.min()) * 0.05).astype(np.int32)
    sim = fk.make_sim(verts, tets, young_modulus=E_MOD, poisson_ratio=args.nu,
                      density=DENSITY, fixed=fixed, volumetric=True)

    mu, _, _ = fk.effective_constants(E_MOD, args.nu, volumetric=True)
    lam = fk.lame_lambda(E_MOD, args.nu)
    print('  %d verts / %d tets, mu = %.5g, lambda = %.5g, lambda/mu = %.2f'
          % (n_v, n_t, mu, lam, lam / mu), flush=True)

    B_all = sim._B.to_numpy()[:n_t].astype(np.float64)
    W_all = sim._W.to_numpy()[:n_t].astype(np.float64)

    seed = int(np.argmax(verts[:, 0]))
    d = np.linalg.norm(verts - verts[seed], axis=1)
    grabbed = np.argsort(d)[:23]
    push = np.array([-args.push, 0.0, 0.0], dtype=np.float32)
    axis = (push / np.linalg.norm(push)).astype(np.float64)
    goal = verts[grabbed] + push
    c = 2.0 * np.sqrt(K_ACCEL)

    def one_frame():
        pos = sim.positions.to_numpy()[grabbed]
        vel = sim.velocities.to_numpy()
        spring = K_ACCEL * (goal - pos)
        mag = np.linalg.norm(spring, axis=1)
        over = mag > A_MAX
        if over.any():
            spring[over] *= (A_MAX / mag[over])[:, None]
        vel[grabbed] += (spring - c * vel[grabbed]) * DT
        sim.velocities.from_numpy(vel)
        sim.step(DT, DAMPING, VMAX, CG_ITERS)

    print('\nnu = %g, warming up %d frames ...' % (args.nu, args.warmup),
          flush=True)
    for _ in range(args.warmup):
        one_frame()

    # Track the grabbed vertex whose force swings most.
    hist = []
    for _ in range(12):
        one_frame()
        sim._clear_forces(n_v)
        sim._get_force(sim._gravity, n_v, n_t)
        hist.append(sim._forces.to_numpy()[grabbed] @ axis)
    h = np.array(hist)
    t = int(grabbed[int(np.argmax(h.max(axis=0) - h.min(axis=0)))])
    incident = np.flatnonzero((tets == t).any(axis=1))
    print('tracking vertex %d, held by %d elements\n' % (t, len(incident)),
          flush=True)

    print('%4s %10s %6s %9s %9s %9s %7s %7s %9s %7s %8s'
          % ('fr', 'F_npy.a', 'elem', 'shear.a', 'vol.a', 'tr(S)-3',
             '|dR|', '|dF|', 'det', '|B|', 'dx_max'))
    print('-' * 104)

    prev_R, prev_F, prev_P = {}, {}, {}
    for f in range(args.show):
        one_frame()
        # Recompute the force from the CURRENT positions, the same way the
        # kernel does, so the split below describes the force that acted.
        sim._clear_forces(n_v)
        sim._get_force(sim._gravity, n_v, n_t)
        f_gpu = float(sim._forces.to_numpy()[t] @ axis)
        pos = sim.positions.to_numpy().astype(np.float64)

        total = np.zeros(3)
        best, best_mag = None, -1.0
        per_elem = {}
        for e in incident:
            row = tets[e]
            W = W_all[e]
            if W <= 0.0:
                continue
            p = pos[row]
            Ds = np.column_stack([p[0] - p[3], p[1] - p[3], p[2] - p[3]])
            F = Ds @ B_all[e]
            R, S, _s = polar(F)
            trS = np.trace(S)
            P_sh = 2.0 * mu * (F - R)
            P_vo = lam * (trS - 3.0) * R
            H_sh = -W * P_sh @ B_all[e].T
            H_vo = -W * P_vo @ B_all[e].T
            # column j of H is the force on vertex j; vertex 3 takes -sum
            k = int(np.flatnonzero(row == t)[0])
            if k == 3:
                c_sh, c_vo = -H_sh.sum(axis=1), -H_vo.sum(axis=1)
            else:
                c_sh, c_vo = H_sh[:, k], H_vo[:, k]
            total += c_sh + c_vo
            per_elem[e] = (c_sh, c_vo, trS, R, F)
            m = abs(float((c_sh + c_vo) @ axis))
            if m > best_mag:
                best_mag, best = m, e

        c_sh, c_vo, trS, R, F = per_elem[best]
        dR = (np.linalg.norm(R - prev_R[best], 'fro')
              if best in prev_R else float('nan'))
        dF = (np.linalg.norm(F - prev_F[best], 'fro')
              if best in prev_F else float('nan'))
        # The last link: is dF large because B is large (geometry) or because
        # the element's own vertices are moving far (dynamics)?
        p_now = pos[tets[best]]
        dx = (float(np.abs(p_now - prev_P[best]).max())
              if best in prev_P else float('nan'))
        prev_R[best], prev_F[best], prev_P[best] = R, F, p_now

        assert abs(f_gpu - float(total @ axis)) < 1e-2 * max(1.0, abs(f_gpu)), \
            'NumPy split does not reproduce the GPU force; the table is fiction'

        print('%4d %10.4g %6d %9.4g %9.4g %9.4f %7.4f %7.3f %9.4f %7.1f %8.4f'
              % (f, float(total @ axis), best,
                 float(c_sh @ axis), float(c_vo @ axis), trS - 3.0,
                 dR, dF, np.linalg.det(F),
                 np.linalg.norm(B_all[best], 'fro'), dx), flush=True)

    print('\nF_gpu and F_npy must track each other, or the split is fiction.')
    print('Then: if |dR| is large while |dF| is small, the rotation is')
    print('jumping between frames and the force jump originates in the polar')
    print('decomposition, not in material stiffness. If both move together,')
    print('the deformation really is reversing and the origin is upstream,')
    print('in the positions the solve produces.')


if __name__ == '__main__':
    main()
