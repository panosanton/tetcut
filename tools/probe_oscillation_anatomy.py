"""What is the immediate, visible signature of one oscillation frame?

Everything measured so far has been an aggregate over a run: a threshold, an
alternation fraction, an inversion count. None of it says WHICH quantity moves
first, and the guesses made from it have been wrong twice. This looks at single
consecutive frames of one vertex and reports every stage of the step, so the
answer comes from reading a table rather than from a theory.

The step is a pipeline:

    _clear_forces -> _get_force -> [drag injects v] -> _cg -> _apply_fixed
                                                           -> _integrate

and the probe calls those stages itself rather than calling step(), so each
intermediate is readable on the same frame without touching the simulator. The
question each column answers:

  F.a        the elastic force the material generates, along the push axis.
             If THIS alternates in sign, the body is genuinely being thrown
             back and forth and the state is the oscillation.
             If it does not, the force is steady and something downstream is
             inventing the reversal.
  v_pre.a    velocity entering the solve, after the drag injection.
  v_cg.a     velocity the implicit solve returns. The comparison between
             v_pre and v_cg is what the solve decided to do.
  v_int.a    velocity after damping and the velocity clamp, which are applied
             OUTSIDE the implicit system and therefore are not covered by its
             stability guarantee.
  |v_cg|     magnitude before the clamp, against v_max. A value pinned at the
             clamp every frame would mean the clamp, not the solver, is
             setting the motion.
  pos.a      where the vertex actually is.

Run:  python tools/probe_oscillation_anatomy.py
      python tools/probe_oscillation_anatomy.py --nu 0.3   (the clean control)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nu', type=float, default=0.45)
    ap.add_argument('--warmup', type=int, default=200)
    ap.add_argument('--show', type=int, default=30)
    ap.add_argument('--push', type=float, default=8.0)
    args = ap.parse_args()

    from tetcut.assets import models_path
    print('building the bunny ...', flush=True)
    mesh = build_tetrahedral('_bunny_jacobson_tet',
                             models_path() / '_bunny_jacobson.obj',
                             target_faces=15000)
    verts = mesh.vertices.astype(np.float32)
    tets = mesh.tetrahedra
    n_v, n_t = len(verts), len(tets)
    print('  %d verts / %d tets' % (n_v, n_t), flush=True)

    y = verts[:, 1]
    fixed = (y < y.min() + (y.max() - y.min()) * 0.05).astype(np.int32)
    sim = fk.make_sim(verts, tets, young_modulus=E_MOD, poisson_ratio=args.nu,
                      density=DENSITY, fixed=fixed, volumetric=True)

    seed = int(np.argmax(verts[:, 0]))
    d = np.linalg.norm(verts - verts[seed], axis=1)
    grabbed = np.argsort(d)[:23]
    push = np.array([-args.push, 0.0, 0.0], dtype=np.float32)
    axis = push / np.linalg.norm(push)
    goal = verts[grabbed] + push
    c = 2.0 * np.sqrt(K_ACCEL)

    # Which element does each grabbed vertex belong to, for a local det(F).
    owner = {int(v): [] for v in grabbed}
    for ti_, row in enumerate(tets):
        for v in row:
            if int(v) in owner:
                owner[int(v)].append(ti_)

    B_all = sim._B.to_numpy()[:n_t]

    def local_min_det(vert, pos):
        els = owner[int(vert)]
        if not els:
            return float('nan')
        p = pos[tets[els]]
        Ds = np.stack([p[:, 0] - p[:, 3], p[:, 1] - p[:, 3],
                       p[:, 2] - p[:, 3]], axis=2)
        return float(np.linalg.det(Ds @ B_all[els]).min())

    def one_frame():
        """One step, with every stage readable. Mirrors _FEMSimulator.step."""
        pos = sim.positions.to_numpy()[grabbed]
        vel = sim.velocities.to_numpy()
        spring = K_ACCEL * (goal - pos)
        mag = np.linalg.norm(spring, axis=1)
        over = mag > A_MAX
        if over.any():
            spring[over] *= (A_MAX / mag[over])[:, None]
        vel[grabbed] += (spring - c * vel[grabbed]) * DT
        sim.velocities.from_numpy(vel)

        sim._clear_forces(n_v)
        sim._get_force(sim._gravity, n_v, n_t)
        F = sim._forces.to_numpy()
        v_pre = sim.velocities.to_numpy()
        sim._cg(DT, CG_ITERS)
        v_cg = sim.velocities.to_numpy()
        sim._apply_fixed(n_v)
        sim._integrate(DT, DAMPING, VMAX, n_v)
        v_int = sim.velocities.to_numpy()
        return F, v_pre, v_cg, v_int, sim.positions.to_numpy()

    print('\nnu = %g, warming up %d frames under the pull ...'
          % (args.nu, args.warmup), flush=True)
    for _ in range(args.warmup):
        one_frame()

    # Track the grabbed vertex whose post-solve velocity swings most, since
    # that is the one the symptom is about.
    swing = np.zeros(len(grabbed))
    hist = []
    for _ in range(12):
        _, _, v_cg, _, _ = one_frame()
        hist.append(v_cg[grabbed] @ axis)
    h = np.array(hist)
    swing = h.max(axis=0) - h.min(axis=0)
    t = int(grabbed[int(np.argmax(swing))])
    print('tracking vertex %d (largest post-solve swing: %.3f)\n'
          % (t, swing.max()), flush=True)

    print('%5s %11s %10s %10s %10s %9s %7s %9s %10s'
          % ('frame', 'F.a', 'v_pre.a', 'v_cg.a', 'v_int.a', '|v_cg|',
             'clamp', 'pos.a', 'minDet'))
    print('-' * 92)
    n_clamped_total = 0
    for f in range(args.show):
        F, v_pre, v_cg, v_int, pos = one_frame()
        mag_cg = float(np.linalg.norm(v_cg[t]))
        clamped = mag_cg > VMAX
        n_clamped_total += int((np.linalg.norm(v_cg[:n_v], axis=1)
                                > VMAX).sum())
        print('%5d %11.4g %10.4f %10.4f %10.4f %9.4f %7s %9.4f %10.4f'
              % (f, float(F[t] @ axis), float(v_pre[t] @ axis),
                 float(v_cg[t] @ axis), float(v_int[t] @ axis), mag_cg,
                 'YES' if clamped else '', float(pos[t] @ axis),
                 local_min_det(t, pos)), flush=True)

    print('\nvertices over v_max = %g, summed over the %d frames shown: %d'
          % (VMAX, args.show, n_clamped_total))
    print('\nRead the F.a column first. A sign that flips with the velocity')
    print('means the material itself is reversing. A steady sign under a')
    print('reversing velocity means the reversal is being introduced after')
    print('the force, by the solve or by the post-solve clamp.')


if __name__ == '__main__':
    main()
