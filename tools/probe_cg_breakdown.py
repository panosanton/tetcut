"""Does the long-standing CG breakdown come from a negative p^T A p?

The open problem (Section 7.6, Table 9.1 "Solver breakdown") is a non-finite
solve that reproduces on a CLEAN 480-element beam with no cutting, at a large
time step with a large iteration count. Chapter 6 proves the operator is
symmetric positive definite by construction and concludes an indefinite step
length "cannot come from the model", leaving two candidates: a non-finite
inverse rest matrix, or single-precision loss of orthogonality.

This probes the second, with a mechanism that was only identified on
2026-11-19 while debugging the corotational tangent. The step length was

    alpha = rz / ti.max(pAp, 1e-30)

which is a guard for a SMALL POSITIVE pAp. For a negative pAp it does not
bound anything: max(-x, 1e-30) is 1e-30 and alpha becomes about 1e30. A
mathematically definite operator can still produce a NEGATIVE COMPUTED pAp in
float32 once the Krylov basis loses orthogonality, which is exactly what a
large time step with a large iteration count provokes. So the two candidates
are not exclusive: loss of orthogonality supplies the negative value and the
guard converts it into an infinity.

If that is the mechanism, the Steihaug truncation that replaced the guard
already fixes the breakdown, and an open problem closes.

What is measured, per configuration:
  - how many iterations produced pAp <= 0, and the smallest value seen
  - whether the solve still went non-finite WITH the truncation in place
    (if it did, something else is also wrong and this is not the whole story)

Reads the diagnostic counters directly rather than through the per-step print,
so the sweep stays quiet.

ONE simulator is built for the whole sweep. `_matmul` takes ti.template()
arguments and recompiles per distinct field object, so a simulator per
configuration would spend far longer compiling than measuring. dt and
cg_iters are ordinary runtime arguments, so the sweep varies them on the same
instance and resets the state in between.

Cost: 480 elements, 20 configurations, 400 steps each. Under a minute after
the one-time compile.

Run:  python tools/probe_cg_breakdown.py
"""
import os
import sys

import numpy as np

# Must be set BEFORE femkit imports the simulator: the trace flag is sniffed
# from argv at import time, and it is what allocates the counters.
if '--tangent-trace' not in sys.argv:
    sys.argv.append('--tangent-trace')

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tests'))
import femkit as fk  # noqa: E402

# The documented repro, not a beam of my own choosing. tests/test_cantilever.py
# defines the mesh the divergence was first seen on: a SLENDER 10:1 beam at
# E = 7.36e7, which is 736 times stiffer than the femkit default. Stiffness is
# the whole point -- A = M - dt^2 K is dominated by the K term at a large time
# step, and that is what makes the iteration lose orthogonality. A first
# attempt at this probe used E = 1.0e5 on a 4:1 beam, found nothing anywhere in
# the sweep, and was measuring the wrong system rather than exonerating the
# guard.
L, BW, HH = 1.0, 0.1, 0.1
E, NU, RHO = 7.36e7, 0.0, 1000.0
DAMPING, VMAX = 0.0, 1.0e9      # no damping, no clamp: nothing hides a blow-up
GRAVITY = (0.0, 0.0, -9.81)     # bending axis of test_cantilever, which loads z
STEPS = 120

# dt = 0.5 with cg_iters = 400 is the configuration reported as diverging.
DTS = (0.1, 0.25, 0.5, 1.0)
ITERS = (100, 200, 400, 800)

# The original failure was BALLISTIC, not non-finite: tip position went
# 0.0001, 9.9, 19.8, 29.7 in exact linear increments, which is a constant
# velocity after a breakdown. Checking isfinite alone would miss it.
RUNAWAY = 10.0 * L

# Default run: the documented configuration only, long enough to match the
# 4,000-step scale the creep measurement next to it used. `--sweep` runs the
# dt/cg_iters grid instead.
LONG_STEPS = 4000


def reset(sim, rest, n):
    pos = np.zeros((sim._capacity_verts, 3), dtype=np.float32)
    pos[:n] = rest
    sim.positions.from_numpy(pos)
    sim.velocities.from_numpy(np.zeros_like(pos))


def run(sim, rest, n, dt, cg_iters):
    reset(sim, rest, n)
    neg_frames = 0
    neg_iters = 0.0
    worst = np.inf
    bad_at = None
    peak = 0.0
    for f in range(STEPS):
        sim.step(dt, DAMPING, VMAX, cg_iters)
        d = sim._tan_diag.to_numpy()
        if d[3] > 0:
            neg_frames += 1
            neg_iters += float(d[3])
            worst = min(worst, float(d[4]))
        # Positions are pulled every tenth frame, not every frame: the readback
        # is a full GPU sync and at 500 CG iterations it dominated the sweep.
        # A blow-up is monotonic and persists, so sampling cannot miss one; it
        # only reports the frame to within ten.
        if f % 5 == 0 or f == STEPS - 1:
            P = sim.positions.to_numpy()[:n]
            peak = max(peak, float(np.abs(np.nan_to_num(P)).max()))
            if not np.isfinite(P).all() or peak > RUNAWAY:
                bad_at = f
                break
    return neg_frames, neg_iters, worst, bad_at, peak


def repro(sim, rest, n, vid, dt, cg_iters, steps):
    """The single documented configuration, run long.

    The creep measurement next to it in the same docstring ran 4,000 steps, so
    a 120-step sweep was never going to reach whatever the integrator does
    after settling for a while. This reports the tip deflection as it goes,
    because the recorded signature is a tip that sits near zero and then moves
    in exact linear increments: ballistic motion, finite, which a
    non-finite check would miss entirely.
    """
    reset(sim, rest, n)
    tip = [vid(20, j, k) for k in range(3) for j in range(3)]
    z0 = float(np.mean(rest[tip, 2]))
    print('  dt=%g cg_iters=%d, %d steps, reporting every 250\n'
          % (dt, cg_iters, steps), flush=True)
    print('%8s %14s %14s %12s' % ('step', 'tip dz', 'max|pos|', 'pAp<=0 its'))
    prev = None
    total_neg = 0
    for f in range(steps):
        sim.step(dt, DAMPING, VMAX, cg_iters)
        total_neg += int(sim._tan_diag.to_numpy()[3])
        if f % 250 == 0 or f == steps - 1:
            P = sim.positions.to_numpy()[:n]
            dz = float(np.mean(P[tip, 2])) - z0
            mx = float(np.abs(np.nan_to_num(P)).max())
            print('%8d %14.6g %14.6g %12d' % (f, dz, mx, total_neg),
                  flush=True)
            if not np.isfinite(P).all() or mx > RUNAWAY:
                print('\n  DIVERGED at step %d. p^T A p went non-positive on '
                      '%d iterations.' % (f, total_neg), flush=True)
                return total_neg, f, prev
            prev = dz
    print('\n  no divergence in %d steps. p^T A p went non-positive on %d '
          'iterations.' % (steps, total_neg), flush=True)
    return total_neg, None, prev


def main():
    verts, tets, vid = fk.grid_mesh(20, 2, 2, size=(L, BW, HH))
    fixed = np.zeros(len(verts), dtype=np.int32)
    for k in range(3):
        for j in range(3):
            fixed[vid(0, j, k)] = 1

    print('clean beam, %d verts / %d tets, no cutting, default (rest-shape) '
          'tangent' % (len(verts), len(tets)))
    print('test_cantilever geometry and material: %gx%gx%g, E=%.3g, nu=%g, '
          'rho=%g' % (L, BW, HH, E, NU, RHO))
    print('gravity along -z, no damping, no velocity clamp')
    print('a run is stopped if it goes non-finite or past |pos| = %g\n'
          % RUNAWAY, flush=True)

    print('  building and compiling ...', flush=True)
    sim = fk.make_sim(verts, tets, young_modulus=E, poisson_ratio=NU,
                      density=RHO, fixed=fixed, gravity=GRAVITY)
    sim._tan_quiet = True
    rest = np.ascontiguousarray(verts, dtype=np.float32)

    if '--sweep' not in sys.argv:
        repro(sim, rest, len(verts), vid, 0.5, 400, LONG_STEPS)
        return

    print('\n%6s %9s %12s %12s %14s %12s %10s'
          % ('dt', 'cg_iters', 'pAp<=0 frm', 'pAp<=0 its', 'min pAp',
             'diverged', 'max|pos|'))
    print('-' * 80)
    any_neg = False
    for dt in DTS:
        for it in ITERS:
            print('  ... dt=%g cg_iters=%d' % (dt, it), flush=True)
            nf, ni, worst, bad_at, peak = run(sim, rest, len(verts), dt, it)
            any_neg = any_neg or nf > 0
            print('%6.3g %9d %12d %12d %14s %12s %10.4g'
                  % (dt, it, nf, int(ni),
                     ('%.4g' % worst) if nf else '-',
                     ('frame %d' % bad_at) if bad_at is not None else 'no',
                     peak), flush=True)

    print()
    if any_neg:
        print('p^T A p went non-positive with the DEFAULT tangent, on a clean')
        print('mesh, with no cutting and no degenerate elements. The operator')
        print('is provably definite, so this is float32 loss of orthogonality,')
        print('and under the previous guard each of those iterations produced')
        print('alpha = rz / 1e-30. That is the breakdown mechanism, and the')
        print('truncation now in _pcg_update_step addresses it.')
    else:
        print('p^T A p stayed positive in every configuration tested.')
        print('Read the diverged column before concluding anything: if')
        print('nothing diverged either, this sweep did not reproduce the')
        print('breakdown at all and therefore says nothing about its cause.')
        print('A test that does not reproduce the failure cannot exonerate')
        print('a suspect. If something DID diverge with pAp positive')
        print('throughout, the guard is genuinely not implicated and the')
        print('cause lies elsewhere.')


if __name__ == '__main__':
    main()
