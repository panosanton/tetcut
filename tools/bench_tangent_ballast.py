"""Could this solver afford a correct tangent?

The Jacobian drops dR/dF, which Section 9.3 identifies as the likely cause of
the overshoot that inverts elements under a stiff material. Adding it back is
arithmetic. The question is whether arithmetic is what this solver pays for.

The scaling sweep says it is not: step cost is flat from 9,384 to 170,424
elements, and a 480-element beam costs the same again, so the bill is kernel
launches rather than flops, and the GPU is largely idle. If that holds, the
missing term is close to free and the expensive part of a proper fix is
Newton iteration (more solves, more launches), not the better tangent.

This measures it instead of arguing it. `tangent_ballast=True` performs the
dR/dF-shaped work in every CG iteration and the once-per-step rotation cache
that a real implementation needs, then multiplies the result by a runtime
zero so nothing moves. Identical answers, honest cost.

Both orders are timed, because the first simulator built in a process pays
JIT costs the second does not, and thermal drift favours whichever runs
first.

Run:  python tools/bench_tangent_ballast.py [--mesh sphere] [--steps 200]
"""
import argparse
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tests'))
import femkit as fk  # noqa: E402

E, NU = 3.5714e4, 0.45
DT, DAMPING, VMAX = 0.01, 2.0, 1.0e9


def time_steps(verts, tets, fixed, ballast, steps, cg_iters, warmup=25):
    sim = fk.make_sim(verts, tets, young_modulus=E, poisson_ratio=NU,
                      fixed=fixed, volumetric=True, corotational_tangent=ballast)

    # nudge it off equilibrium so the solve has real work to do
    pos = sim.positions.to_numpy()
    pos[:len(verts)] = fk.apply_affine(verts, np.diag([1.0, 1.0, 0.97]))
    sim.positions.from_numpy(pos)

    import taichi as ti
    for _ in range(warmup):
        sim.step(DT, DAMPING, VMAX, cg_iters)
    ti.sync()

    per_step = []
    for _ in range(steps):
        t0 = time.perf_counter()
        sim.step(DT, DAMPING, VMAX, cg_iters)
        ti.sync()
        per_step.append((time.perf_counter() - t0) * 1000.0)
    return sim, per_step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nx', type=int, default=56)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--cg_iters', type=int, default=20)
    args = ap.parse_args()

    verts, tets, vid = fk.grid_mesh(args.nx, 12, 12, size=(2.0, 0.5, 0.5))
    fixed = np.zeros(len(verts), dtype=np.int32)
    for k in range(13):
        for j in range(13):
            fixed[vid(0, j, k)] = 1

    print('mesh %d verts / %d tets, nu = %.2f volumetric, cg_iters = %d'
          % (len(verts), len(tets), NU, args.cg_iters))
    print('%d timed steps per configuration, after 25 warmup\n' % args.steps)

    results = {}
    for order, (first, second) in enumerate(((False, True), (True, False))):
        for ballast in (first, second):
            _, t = time_steps(verts, tets, fixed, ballast, args.steps,
                              args.cg_iters)
            key = ('ballast' if ballast else 'baseline')
            results.setdefault(key, []).extend(t)
            print('  pass %d  %-9s median %7.3f ms   p95 %7.3f ms'
                  % (order + 1, key, statistics.median(t),
                     sorted(t)[int(0.95 * len(t))]))

    b = statistics.median(results['baseline'])
    g = statistics.median(results['ballast'])
    print('\nbaseline %.3f ms   with dR/dF arithmetic %.3f ms'
          % (b, g))
    print('overhead %+.3f ms  (%+.1f%%)' % (g - b, 100.0 * (g - b) / b))
    print()
    if abs(g - b) / b < 0.05:
        print('Under 5%%: the arithmetic disappears into the idle time the')
        print('flat-scaling result predicts. A correct tangent is affordable,')
        print('and the cost of a proper fix is Newton iteration, not this.')
    else:
        print('Over 5%%: this term is NOT free, so the launch-bound reading')
        print('does not extend this far and a correct tangent has a real price.')


if __name__ == '__main__':
    main()
