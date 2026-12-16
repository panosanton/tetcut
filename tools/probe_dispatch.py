"""Is the delivered solver still bound by Python-side kernel dispatch?

The thesis says the solver "is bound by per-step kernel launch overhead
rather than by arithmetic" and that "the GPU is substantially idle". That
diagnosis was established on a build making about 110 Python kernel calls
per step. The delivered build fuses the PCG iteration and makes about a
third of that, and the claim had not been re-quantified since. This probe
measures it on the delivered solver, so the thesis can state a measured
split rather than inherit one.

Every mesh is measured FIVE times by default. A single run gives a number
with no idea of its range, and this project has already had to withdraw
figures for exactly that reason: run-to-run spread on the cut-dependent
columns of the scaling table is around 14 per cent, and the first run of a
session is an outlier beyond the spread while the GPU warms. So each
quantity below is reported as a median over the repeats with its minimum
and maximum, and every individual repeat goes into the run log. The
warmup happens once, before the first repeat, because Taichi JIT is a
one-time cost and not part of what is being measured.

Four measurements per repeat, in increasing order of strength.

1. DISPATCH COUNT. How many Python-side Taichi kernel calls one step
   actually makes, counted by wrapping every kernel on the simulator
   instance rather than by reading the source. An assumed count is what
   went stale last time.

2. DRAIN TEST, against the SIMULATOR's step and not the method's. Run N
   steps with no synchronisation, then synchronise: the enqueue is what
   the host spent dispatching and the drain is what the device still had
   outstanding. This has to bypass FEMMethod.step, which ends in
   _debug_step, whose first line reads a field back to the host and so
   blocks until the device is idle. Run around the method, the test can
   only ever report a drain of zero, and in its first version it did,
   which is why it is now run around _FEMSimulator.step. The method-level
   readback is measured separately rather than merely avoided, because
   what the delivered step pays for ungated debugging instrumentation is
   worth a figure of its own.

3. DISPATCH FLOOR. The per-call cost of `_clear_forces`, which only zeroes
   a vector field, so whatever it costs is very nearly pure dispatch.

4. THE DECISIVE EXPERIMENT: step cost against CG iteration count, on two
   meshes an order of magnitude apart. Varying `cg_iters` varies the
   dispatch count linearly with everything else held fixed, so fitting
   step = a + b * iters separates the fixed part from the marginal cost of
   one iteration. Then:

     - if b is the same on both meshes, an iteration's marginal cost does
       not depend on how much arithmetic it does, which is overhead;
     - if b scales with element count, it is arithmetic.

   b minus the dispatch floor is the GPU work inside one iteration. With
   repeats, the ranges of b on the two meshes can be compared rather than
   just the two point values, which is what decides whether a difference
   between them means anything.

Nothing here perturbs the solver: the kernel wrappers only count, and they
are removed before any timed phase.

    python tools/probe_dispatch.py
    python tools/probe_dispatch.py --repeats 3
    python tools/probe_dispatch.py --meshes liver-smooth _bunny_jacobson
    python tools/probe_dispatch.py --kernel-profile --repeats 3

Roughly four to six minutes for two meshes at five repeats. Progress is
printed per repeat and every repeat is written to the run log as it
finishes, so an interrupted run still leaves what it had measured.
"""
import sys
from pathlib import Path

# A measurement that exists only in the scrollback is a measurement that
# has to be taken again. Several figures in the write-up had to be
# re-derived for exactly that reason and two were attributed to the wrong
# build, so every run of this tool leaves a file: --bench-json names it,
# and without the flag we supply the project's run-log directory. This has
# to happen before tetcut is imported, because bench_utils reads the flag
# straight out of argv at import time.
_RUNS = Path(__file__).resolve().parents[2] / 'thesis-report' / 'runs'
DEFAULT_LOG = str(_RUNS / 'dispatch_delivered.json')

# --kernel-profile is a MODE, not a phase, for two reasons. Taichi's
# kernel_profiler is set at ti.init, which happens when tetcut is
# imported, so it cannot be on for one phase and off for another in the
# same process. And it roughly halves fps (dba9bd9: 29 to 15 on the FEM
# bunny), so every wall-clock figure a profiled run produces is inflated.
# Writing those into the same log as the clean figures is the
# two-builds-one-number hazard this project has already been bitten by,
# so a profiled run gets its own file and never touches the other one.
KERNEL_PROFILE = '--kernel-profile' in sys.argv
if KERNEL_PROFILE:
    DEFAULT_LOG = str(_RUNS / 'kernel_profile.json')
    if '--profile-kernels' not in sys.argv:
        # Must precede the tetcut import: ti.init reads it from argv.
        sys.argv += ['--profile-kernels']
if '--no-log' not in sys.argv and '--bench-json' not in sys.argv:
    sys.argv += ['--bench-json', DEFAULT_LOG]

import argparse                                              # noqa: E402
import contextlib                                            # noqa: E402
import io as _io                                             # noqa: E402
import re                                                    # noqa: E402
import time                                                  # noqa: E402

import numpy as np                                           # noqa: E402
import taichi as ti                                          # noqa: E402

from tetcut import bench_utils as bench                      # noqa: E402
from tetcut.meshing.build import build_tetrahedral           # noqa: E402
from tetcut.assets import models_path                        # noqa: E402
from tetcut.methods.simulation_method import FEMMethod       # noqa: E402

MESH_CONFIG = {
    'sphere':           None,
    'liver-smooth':     3500,
    'cow':              None,
    'teapot':           None,
    '_bunny_jacobson':  15000,
}

# Matches tools/bench_fem_pipeline.py, which produced tab:scaling, so a
# figure here is comparable with one there. Gravity off, as the thesis
# configuration has it.
SIM_PARAMS = dict(
    time_step           = 0.01,
    substeps            = 1,
    stiffness           = 200.0,
    damping             = 2.0,
    total_mass          = 100.0,
    gravity             = [0.0, 0.0, 0.0],
    opening_speed       = 5.0,
    v_max               = 20.0,
    spring_damping      = 0.0,
    blade_speed         = 0.5,
    opening_ramp_frames = 20,
)

# Every Taichi kernel a step can reach. Named explicitly rather than
# discovered. Note the limit of that: Counter reports names in this list
# that are ABSENT from the simulator, so a kernel that is called but not
# listed here is invisible to the count. Two such exist on the method
# path, the internal copy kernels behind _debug_step's two field
# readbacks, so the method's true launch count is two above the figure
# reported as calls per step.
KERNELS = [
    '_clear_forces', '_get_force', '_apply_spring_forces', '_cache_tangent',
    '_get_b', '_build_diag', '_matmul', '_pcg_init', '_cg_iter',
    '_apply_fixed', '_integrate', '_add_vel_scalar',
]


class Counter:
    """Counts calls to each named kernel on one simulator instance.

    Taichi kernels are class attributes, so an instance attribute of the
    same name shadows them for the duration, and `self._cg_iter(...)`
    inside the solver resolves to the wrapper.
    """

    def __init__(self, sim, names):
        self.sim = sim
        self.counts = {}
        self.missing = []
        self._installed = []
        for name in names:
            original = getattr(sim, name, None)
            if original is None:
                self.missing.append(name)
                continue
            self.counts[name] = 0
            setattr(sim, name, self._wrap(name, original))
            self._installed.append(name)

    def _wrap(self, name, original):
        def counted(*a, **kw):
            self.counts[name] += 1
            return original(*a, **kw)
        return counted

    def remove(self):
        """Restore the class kernels, so nothing timed later is wrapped."""
        for name in self._installed:
            self.sim.__dict__.pop(name, None)
        self._installed = []

    def total(self):
        return sum(self.counts.values())


def stats(values):
    """Median with the range it came from.

    The median rather than the mean because one scheduler hiccup should
    not move the headline figure, and the min and max rather than a
    standard deviation because five samples do not support a
    distributional claim and a reader can see a range for what it is.
    `spread_pct` is the full range as a percentage of the median, which is
    the quantity this project already quotes for run-to-run variation.
    """
    v = sorted(float(x) for x in values)
    n = len(v)
    med = v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])
    return {'median': med, 'min': v[0], 'max': v[-1], 'n': n,
            'spread_pct': (v[-1] - v[0]) / med * 100.0 if med else 0.0}


def fmt(s, places=4):
    """median [min, max] with the spread, for one summary line."""
    return ('%.*f [%.*f, %.*f]  %4.1f%%'
            % (places, s['median'], places, s['min'], places, s['max'],
               s['spread_pct']))


def block_ms(method, dt, steps):
    """Mean ms per step with a single sync at the end.

    One sync for the whole block rather than one per step, because a
    per-step sync inserts a barrier that is part of what is being measured.
    """
    ti.sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        method.step(dt)
    ti.sync()
    return (time.perf_counter() - t0) * 1e3 / steps


def drain_test(method, sim, dt, steps, args):
    """Separate host dispatch from device residue, around the SIMULATOR.

    Not around method.step: that ends in _debug_step, which reads a field
    back and therefore blocks until the device is idle, so the queue is
    empty every time it returns and the drain is zero by construction
    rather than by measurement. _FEMSimulator.step holds no readback.

    The method-level overhead is measured too, as the difference between
    the two over the same number of steps, because that difference is
    what the ungated debugging readback costs the delivered build.
    """
    damping = float(method._params.get('damping', 1.0))
    v_max = float(method._params.get('v_max', 10.0))
    iters = int(method._params.get('cg_iters', 20))

    ti.sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        sim.step(dt, damping=damping, v_max=v_max, cg_iters=iters)
    t1 = time.perf_counter()          # the host has finished dispatching
    ti.sync()
    t2 = time.perf_counter()          # the device has finished working
    enq = (t1 - t0) * 1e3 / steps
    drain = (t2 - t1) * 1e3 / steps

    # The same work through the method, for the difference.
    ti.sync()
    t3 = time.perf_counter()
    for _ in range(steps):
        method.step(dt)
    ti.sync()
    via_method = (time.perf_counter() - t3) * 1e3 / steps

    return {
        'steps': steps,
        'enqueue_ms_per_step': enq,
        'drain_ms_per_step': drain,
        'total_ms_per_step': enq + drain,
        'device_share_pct': 100.0 * drain / (enq + drain) if enq + drain else 0.0,
        'method_step_ms': via_method,
        'simulator_step_ms': enq + drain,
        'method_overhead_ms': via_method - (enq + drain),
    }


def floor_ms(sim, reps):
    """Per-call cost of a kernel that only zeroes a field: the dispatch
    floor, since there is next to no GPU work in it."""
    nv = sim._n_verts
    sim._clear_forces(nv)
    ti.sync()
    t0 = time.perf_counter()
    for _ in range(reps):
        sim._clear_forces(nv)
    ti.sync()
    return (time.perf_counter() - t0) * 1e3 / reps


def one_repeat(method, sim, dt, name, rep, args):
    """One full measurement of one mesh. Logged as it completes."""
    d = drain_test(method, sim, dt, args.drain_steps, args)
    residue = d['device_share_pct']
    bench.record_event('drain_test', mesh=name, repeat=rep,
                       gpu_residue_pct=residue, **d)

    fl = floor_ms(sim, args.floor_reps)
    bench.record_event('dispatch_floor', mesh=name, repeat=rep,
                       ms_per_call=fl, reps=args.floor_reps,
                       kernel='_clear_forces')

    sweep = []
    for it in args.iters_sweep:
        # cg_iters is read out of _params on every step (see
        # FEMMethod.step), so _params is the only place that changes it.
        method._params['cg_iters'] = it
        sweep.append({'cg_iters': it,
                      'ms_per_step': block_ms(method, dt, args.steps)})
    method._params['cg_iters'] = args.cg_iters
    bench.record_table('dispatch_sweep', ['cg_iters', 'ms_per_step'], sweep,
                       mesh=name, repeat=rep, steps_per_point=args.steps)

    xs = np.array([s['cg_iters'] for s in sweep], dtype=float)
    ys = np.array([s['ms_per_step'] for s in sweep], dtype=float)
    b, a = np.polyfit(xs, ys, 1)
    resid = ys - (a + b * xs)
    r2 = (1 - (resid ** 2).sum() / ((ys - ys.mean()) ** 2).sum()
          if len(ys) > 1 else float('nan'))
    fit = {
        'intercept_ms': float(a),
        'ms_per_iteration': float(b),
        'max_abs_residual_ms': float(np.abs(resid).max()),
        'r2': float(r2),
        'gpu_work_per_iteration_ms': float(b - fl),
        'step_at_nominal_ms': float(a + b * args.cg_iters),
    }
    bench.record_event('dispatch_fit', mesh=name, repeat=rep, **fit)

    print('    rep %d/%d  enq %7.3f  drain %7.4f (%.1f%%)  dbg %+.3f  '
          'floor %.4f  fit %.3f + %.4f  step@%d %7.3f'
          % (rep, args.repeats, d['enqueue_ms_per_step'],
             d['drain_ms_per_step'], d['device_share_pct'],
             d['method_overhead_ms'], fl, a, b, args.cg_iters,
             fit['step_at_nominal_ms']), flush=True)

    return {'drain': d, 'residue_pct': residue, 'floor': fl, 'fit': fit,
            'sweep': sweep}


def _at_cap(r, args):
    """The TIMED ms/step at the nominal cap, falling back to the fit.

    Two summary keys divide by a step cost, and both must divide by this
    one rather than by `fit['step_at_nominal_ms']`, which is
    `intercept + cap * slope` and therefore a property of the regression.
    `drift_first_to_last_pct` was corrected to use this in an earlier
    round; `dispatch_share_pct` was not, and the thesis quoted it for days
    (ch6:159, 50 and 44 per cent, where the timed denominator gives 47 and
    46). Promoted from a closure inside `probe_mesh` so both callers reach
    it. Pass P8, 2026-12-16.
    """
    for row in r['sweep']:
        if row['cg_iters'] == args.cg_iters:
            return row['ms_per_step']
    # The fallback is LOUD. Silently returning the fitted step here would
    # quietly restore the denominator this function exists to replace, and
    # the figure would look measured. Raised by the re-check of pass P8.
    print('    WARNING: --cg_iters %d is not in the sweep grid %s, so the '
          'FITTED step is being used as the denominator. Any share or '
          'drift computed from this run is a property of the regression, '
          'not a measurement.'
          % (args.cg_iters, [row['cg_iters'] for row in r['sweep']]),
          flush=True)
    return r['fit']['step_at_nominal_ms']


def probe_mesh(name, args):
    print('=' * 78)
    print('%s' % name)
    print('=' * 78)

    t0 = time.perf_counter()
    tet_mesh = build_tetrahedral(
        '%s_tet' % name,
        models_path() / ('%s.obj' % name),
        target_faces=MESH_CONFIG.get(name),
        tet_scale=1.0,
    )
    tetgen_s = time.perf_counter() - t0
    n_v, n_t = len(tet_mesh.vertices), len(tet_mesh.tetrahedra)
    print('  tetrahedralisation %.2f s -> %s verts, %s tets'
          % (tetgen_s, format(n_v, ','), format(n_t, ',')))
    bench.record_event('mesh', mesh=name, n_verts=n_v, n_tets=n_t,
                       tetgen_s=tetgen_s)

    method = FEMMethod(cg_iters=args.cg_iters, sliver_vol_threshold=1e-5,
                       progressive_cut=True)
    method.initialize(tet_mesh, SIM_PARAMS)
    dt = method.time_step
    sim = method._simulator

    # Once, not per repeat: JIT is a one-time cost, not part of the
    # measurement. Doing it per repeat would hide a cold first repeat.
    print('  warmup %d steps (absorbs Taichi JIT)' % args.warmup, flush=True)
    for _ in range(args.warmup):
        method.step(dt)
    ti.sync()

    # ---- the dispatch count, and the plumbing behind the sweep --------
    counter = Counter(sim, KERNELS)
    method.step(dt)
    ti.sync()
    per_step = dict(counter.counts)
    total = counter.total()
    missing = list(counter.missing)
    counter.remove()

    probe_iters = args.cg_iters + 7
    method._params['cg_iters'] = probe_iters
    c2 = Counter(sim, KERNELS)
    method.step(dt)
    ti.sync()
    moved = c2.counts.get('_cg_iter', 0) - per_step.get('_cg_iter', 0)
    c2.remove()
    method._params['cg_iters'] = args.cg_iters
    bench.record_event('plumbing_check', mesh=name,
                       delta_requested=probe_iters - args.cg_iters,
                       delta_observed=moved,
                       ok=(moved == probe_iters - args.cg_iters))
    if moved != probe_iters - args.cg_iters:
        raise SystemExit(
            'cg_iters does not reach the solver: raising it by %d changed '
            'the _cg_iter count by %d. The sweep would measure nothing. '
            'Check how FEMMethod.step reads cg_iters.'
            % (probe_iters - args.cg_iters, moved))
    print('  cg_iters plumbing verified: +%d iterations -> +%d _cg_iter '
          'calls' % (probe_iters - args.cg_iters, moved))

    bench.record_event('dispatch_count', mesh=name, calls_per_step=total,
                       per_kernel=per_step, uncounted_names=missing,
                       cg_iters=args.cg_iters)
    print('  Python kernel calls per step: %d  (%s)'
          % (total, ', '.join('%s x%d' % (k, v) for k, v in
                              sorted(per_step.items(), key=lambda kv: -kv[1])
                              if v)))
    if missing:
        print('  (not present on this build: %s)' % ', '.join(missing))

    # ---- the repeats --------------------------------------------------
    print('  %d repeats:' % args.repeats, flush=True)
    reps = [one_repeat(method, sim, dt, name, i + 1, args)
            for i in range(args.repeats)]

    summary = {
        'enqueue_ms_per_step': stats(
            [r['drain']['enqueue_ms_per_step'] for r in reps]),
        'drain_ms_per_step': stats(
            [r['drain']['drain_ms_per_step'] for r in reps]),
        'gpu_residue_pct': stats([r['residue_pct'] for r in reps]),
        'method_overhead_ms': stats(
            [r['drain']['method_overhead_ms'] for r in reps]),
        'simulator_step_ms': stats(
            [r['drain']['simulator_step_ms'] for r in reps]),
        'floor_ms_per_call': stats([r['floor'] for r in reps]),
        'intercept_ms': stats([r['fit']['intercept_ms'] for r in reps]),
        'ms_per_iteration': stats(
            [r['fit']['ms_per_iteration'] for r in reps]),
        'step_at_nominal_ms': stats(
            [r['fit']['step_at_nominal_ms'] for r in reps]),
        'r2': stats([r['fit']['r2'] for r in reps]),
    }
    med_it = summary['ms_per_iteration']['median']
    med_floor = summary['floor_ms_per_call']['median']
    summary['gpu_work_per_iteration_ms'] = med_it - med_floor
    # Divided by the TIMED step at the nominal cap, not the fitted one.
    # This used to use summary['step_at_nominal_ms'], which made the share
    # a share of a regression rather than of a measured step: on the
    # delivered run it read 50.2 and 43.6 per cent, a six-point gap
    # between the meshes, where the timed denominator gives 47.0 and 45.6,
    # a gap of under a point and a half, because the fit reverses which
    # mesh is dearer. The correction below was already made for
    # drift_first_to_last_pct for exactly this reason, and MEASUREMENTS.md
    # already told readers not to quote that key -- but this one was
    # quoted in the thesis and was missed. Found by pass P8, 2026-12-16.
    summary['step_at_cap_ms'] = stats([_at_cap(r, args) for r in reps])
    med_step = summary['step_at_cap_ms']['median']
    summary['dispatch_share_pct'] = (100.0 * total * med_floor / med_step
                                     if med_step else 0.0)

    # A systematic rise from the first repeat to the last is the
    # signature of thermal throttling on a laptop, which this project has
    # been caught by before (bunny read 31.5 fps throttled against 42.7
    # clean). A median over five repeats would hide it, so it is tested
    # for and reported rather than smoothed away.
    #
    # Keyed off the TIMED step at the nominal cap, not the fitted one. It
    # used to use fit['step_at_nominal_ms'], which made it a drift in the
    # regression rather than in the machine: on run 2 that read +17.8 per
    # cent on the liver and tripped the flag below, where the timed cap
    # measurement drifted +3.4, the difference being almost entirely one
    # repeat whose fit traded intercept against slope.
    first = _at_cap(reps[0], args)
    last = _at_cap(reps[-1], args)
    drift = (last - first) / first * 100.0 if first else 0.0
    summary['drift_first_to_last_pct'] = drift

    bench.record_event('mesh_summary', mesh=name, n_tets=n_t,
                       calls_per_step=total, repeats=args.repeats, **summary)

    print('  SUMMARY over %d repeats, median [min, max] and full spread:'
          % args.repeats)
    print('    enqueue ms/step     %s' % fmt(summary['enqueue_ms_per_step'], 3))
    print('    drain ms/step       %s' % fmt(summary['drain_ms_per_step'], 4))
    print('    device share %%      %s' % fmt(summary['gpu_residue_pct'], 3))
    print('    simulator step ms   %s' % fmt(summary['simulator_step_ms'], 3))
    print('    debug readback ms   %s' % fmt(summary['method_overhead_ms'], 3))
    print('    floor ms/call       %s' % fmt(summary['floor_ms_per_call'], 4))
    print('    fixed ms            %s' % fmt(summary['intercept_ms'], 3))
    print('    ms per iteration    %s' % fmt(summary['ms_per_iteration'], 4))
    # Both denominators are printed, and labelled, because quoting the
    # wrong one of them put two wrong figures in the thesis for days. The
    # FITTED step is intercept + cap * slope; the TIMED one is the measured
    # ms/step at that cap. They disagree, and on the delivered run they
    # disagree about which mesh is dearer.
    print('    step@%-2d ms fitted   %s'
          % (args.cg_iters, fmt(summary['step_at_nominal_ms'], 3)))
    print('    step@%-2d ms timed    %s   <- shares divide by this'
          % (args.cg_iters, fmt(summary['step_at_cap_ms'], 3)))
    print('    R2                  %s' % fmt(summary['r2'], 5))
    print('    GPU work/iteration  %.4f ms   dispatch share %.1f%%'
          % (summary['gpu_work_per_iteration_ms'],
             summary['dispatch_share_pct']))
    print('    drift rep1 -> rep%d  %+.1f%%%s'
          % (args.repeats, drift,
             '   <-- check for thermal throttling' if drift > 10 else ''))
    print()

    return {'mesh': name, 'n_verts': n_v, 'n_tets': n_t,
            'calls_per_step': total, 'summary': summary, 'repeats': reps}



# Taichi prints its profile as a fixed-width table. The shape, from
# taichi/profiler/kernel_profiler.py, is
#
#   [ 11.52%   0.123 s   1000x |     0.101      0.123      0.456 ms] name
#
# i.e. share, total seconds, call count, then min / avg / max in ms, then
# the kernel's mangled name. Parsed tolerantly, and the raw text is kept
# either way: a parse bug must not be able to lose this measurement for a
# second time.
PROF_ROW = re.compile(
    r'\[\s*([\d.]+)\s*%\s+([\d.]+)\s*s\s+(\d+)x\s*\|'
    r'\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*ms\]\s*(\S+)')


def parse_profile(text):
    """Rows from Taichi's printed table, best effort."""
    rows = []
    for m in PROF_ROW.finditer(text):
        rows.append([m.group(7),              # kernel
                     int(m.group(3)),         # calls
                     float(m.group(2)) * 1e3,  # total ms
                     float(m.group(5)),       # avg ms
                     float(m.group(4)),       # min ms
                     float(m.group(6)),       # max ms
                     float(m.group(1))])      # per cent of device time
    return rows


def kernel_profile(method, sim, dt, name, args, rep=1):
    """Device time per step, and where inside a step it goes.

    One call is one repeat. The caller runs several on the same built
    mesh, because what varies between repeats is the machine and not the
    mesh.

    The headline figure comes from get_kernel_profiler_total_time(), which
    is a single number and involves no kernel names, so nothing about
    Taichi's name mangling can break it. The per-kernel split is parsed
    from the printed table and the printed table is stored verbatim.
    """
    damping = float(method._params.get('damping', 1.0))
    v_max = float(method._params.get('v_max', 10.0))
    iters = int(method._params.get('cg_iters', 20))
    steps = args.profile_steps

    # Warm the JIT and then start from a clean slate, or the figures carry
    # compilation and the warmup's own launches.
    for _ in range(args.warmup):
        sim.step(dt, damping=damping, v_max=v_max, cg_iters=iters)
    ti.sync()
    ti.profiler.clear_kernel_profiler_info()

    t0 = time.perf_counter()
    for _ in range(steps):
        sim.step(dt, damping=damping, v_max=v_max, cg_iters=iters)
    ti.sync()
    wall_ms = (time.perf_counter() - t0) * 1e3 / steps

    device_total_s = float(ti.profiler.get_kernel_profiler_total_time())
    device_ms = device_total_s * 1e3 / steps

    # Capture rather than print. Taichi's profiler print is Python-side,
    # so redirecting sys.stdout catches it; if a future version prints
    # from C++ the text comes back empty and the total above still stands,
    # which is why the total is the primary figure and not the table.
    buf = _io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ti.profiler.print_kernel_profiler_info()
    except Exception as exc:                            # pragma: no cover
        buf.write('[capture failed: %s]' % exc)
    text = buf.getvalue()
    rows = parse_profile(text)

    # Corroboration only. Taichi mangles the names of kernels defined as
    # methods on a data-oriented class, so most of these are expected to
    # miss; the ones that resolve are a cross-check on the parsed table.
    named = {}
    for k in KERNELS:
        try:
            q = ti.profiler.query_kernel_profiler_info(k)
            if q is not None and getattr(q, 'counter', 0):
                named[k] = {'calls': int(q.counter),
                            'avg_ms': float(q.avg),
                            'min_ms': float(q.min),
                            'max_ms': float(q.max)}
        except Exception:
            pass

    share = 100.0 * device_ms / wall_ms if wall_ms else 0.0
    bench.record_event(
        'kernel_profile', mesh=name, rep=rep, repeats=args.repeats,
        steps=steps, cg_iters=iters,
        wall_ms_per_step=wall_ms, device_ms_per_step=device_ms,
        device_share_of_step_pct=share,
        device_total_s=device_total_s,
        parsed_rows=len(rows), named_resolved=sorted(named),
        profiler_text=text)
    if rows:
        bench.record_table(
            'kernel_profile_rows',
            ['kernel', 'calls', 'total_ms', 'avg_ms', 'min_ms', 'max_ms',
             'pct_of_device_time'],
            rows, mesh=name, rep=rep, steps=steps, cg_iters=iters)
    if named:
        bench.record_event('kernel_profile_named', mesh=name, rep=rep,
                           **named)

    print('  PROFILED %d steps at cg_iters=%d   [repeat %d of %d]'
          % (steps, iters, rep, args.repeats))
    print('    wall       %8.3f ms/step  (INFLATED: the profiler roughly'
          % wall_ms)
    print('                                  halves fps, so do not quote'
          ' this)')
    print('    device     %8.3f ms/step' % device_ms)
    print('    device is  %8.1f %% of a profiled step' % share)
    print('    kernels parsed from the table: %d' % len(rows))
    for r in rows[:12]:
        print('      %-44s %6.2f %%  %8.3f ms total  %5dx'
              % (r[0][:44], r[6], r[2], r[1]))
    if not rows:
        print('      table not parsed; the verbatim text is in the log')
    print()
    return {'mesh': name, 'rep': rep, 'wall_ms_per_step': wall_ms,
            'device_ms_per_step': device_ms,
            'device_share_of_step_pct': share, 'rows': rows,
            'device_total_s': device_total_s}


def summarise_profile(name, reps):
    """Median and range over the repeats, overall and per kernel.

    Per-kernel rows are keyed by Taichi's mangled kernel name and carry
    the number of repeats each one appeared in, so a kernel missing from
    one table shows up as a smaller n rather than being averaged in as a
    zero. Sorted by median share of device time.
    """
    dev = stats([r['device_ms_per_step'] for r in reps])
    wall = stats([r['wall_ms_per_step'] for r in reps])
    shr = stats([r['device_share_of_step_pct'] for r in reps])

    acc = {}
    for r in reps:
        for row in r['rows']:
            d = acc.setdefault(row[0], {'pct': [], 'total': [],
                                        'calls': set()})
            d['pct'].append(row[6])
            d['total'].append(row[2])
            d['calls'].add(row[1])
    table = []
    for k, d in acc.items():
        sp, st = stats(d['pct']), stats(d['total'])
        table.append([k, min(d['calls']), max(d['calls']), len(d['pct']),
                      sp['median'], sp['min'], sp['max'],
                      st['median'], st['min'], st['max']])
    table.sort(key=lambda row: -row[4])

    bench.record_event('kernel_profile_summary', mesh=name,
                       repeats=len(reps),
                       device_ms_per_step=dev, wall_ms_per_step=wall,
                       device_share_of_step_pct=shr)
    if table:
        bench.record_table(
            'kernel_profile_summary_rows',
            ['kernel', 'calls_min', 'calls_max', 'repeats_seen',
             'pct_median', 'pct_min', 'pct_max',
             'total_ms_median', 'total_ms_min', 'total_ms_max'],
            table, mesh=name, repeats=len(reps))

    print('  OVER %d REPEATS, median [min, max] and spread:' % len(reps))
    print('    device ms/step     %s' % fmt(dev, 3))
    print('    wall ms/step       %s   (INFLATED by the profiler)'
          % fmt(wall, 3))
    print('    device %% of step   %s' % fmt(shr, 1))
    if table:
        print('    per kernel, median share [min, max], seen in n repeats:')
        for row in table[:12]:
            print('      %-40s %6.2f [%6.2f, %6.2f] %%  n=%d  %5dx'
                  % (row[0][:40], row[4], row[5], row[6], row[3], row[2]))
    print()
    return {'mesh': name, 'repeats': len(reps),
            'device_ms_per_step': dev['median'], 'device_stats': dev,
            'wall_stats': wall, 'share_stats': shr, 'kernels': table}


def profile_mesh(name, args):
    """Build one mesh once and profile it args.repeats times.

    No timed phase runs in this mode. The mesh is built once because
    tetrahedralisation is not what is being measured and rebuilding it
    would change nothing about the device.
    """
    print('=' * 78)
    print('%s   [KERNEL PROFILE MODE]' % name)
    print('=' * 78)
    t0 = time.perf_counter()
    tet_mesh = build_tetrahedral(
        '%s_tet' % name,
        models_path() / ('%s.obj' % name),
        target_faces=MESH_CONFIG.get(name),
        tet_scale=1.0,
    )
    n_v, n_t = len(tet_mesh.vertices), len(tet_mesh.tetrahedra)
    print('  tetrahedralisation %.2f s -> %s verts, %s tets'
          % (time.perf_counter() - t0, format(n_v, ','), format(n_t, ',')))
    bench.record_event('mesh', mesh=name, n_verts=n_v, n_tets=n_t,
                       mode='kernel_profile')
    method = FEMMethod(cg_iters=args.cg_iters, sliver_vol_threshold=1e-5,
                       progressive_cut=True)
    method.initialize(tet_mesh, SIM_PARAMS)
    reps = []
    for r in range(1, args.repeats + 1):
        reps.append(kernel_profile(method, method._simulator,
                                   method.time_step, name, args, rep=r))
        bench.flush()
    out = summarise_profile(name, reps)
    out.update(n_verts=n_v, n_tets=n_t)
    return out


def run_kernel_profile(args):
    """--kernel-profile mode: device time, and nothing else.

    Answers the two questions ch6 currently has to bound rather than
    state. How much of a step is device work, and does device work scale
    with element count? The second needs both meshes, so a one-mesh run
    answers half of it.
    """
    print('Kernel profile on the delivered solver.')
    print('Taichi kernel_profiler is ON, which roughly halves fps, so the')
    print('wall-clock figures this prints are INFLATED and are reported')
    print('only to put the device figure in proportion. The device time')
    print('itself is what this mode is for.')
    print('%d meshes x %d repeats x %d profiled steps = %s steps, plus '
          'tetrahedralisation and JIT.'
          % (len(args.meshes), args.repeats, args.profile_steps,
             format(len(args.meshes) * args.repeats * args.profile_steps,
                    ',')))
    print()
    if len(args.meshes) < 2:
        print('NOTE: one mesh answers where device time goes but not')
        print('whether it scales with element count. Two meshes answer')
        print('both.')
        print()
    bench.record_params(mode='kernel_profile', meshes=list(args.meshes),
                        repeats=args.repeats, cg_iters=args.cg_iters,
                        profile_steps=args.profile_steps,
                        warmup=args.warmup, **SIM_PARAMS)

    results = []
    for name in args.meshes:
        try:
            results.append(profile_mesh(name, args))
        except Exception as exc:
            print('  FAILED on %s: %s' % (name, exc))
            bench.record_event('kernel_profile_failed', mesh=name,
                               error=str(exc))
        bench.flush()

    if len(results) >= 2:
        lo, hi = results[0], results[-1]
        tets = hi['n_tets'] / lo['n_tets'] if lo['n_tets'] else 0.0
        a, b = lo['device_stats'], hi['device_stats']
        d_lo, d_hi = a['median'], b['median']
        ratio = d_hi / d_lo if d_lo else 0.0
        # The widest ratio the repeats admit, which is what decides
        # whether a departure from proportionality survives the noise.
        r_hi = b['max'] / a['min'] if a['min'] else 0.0
        r_lo = b['min'] / a['max'] if a['max'] else 0.0
        print('=' * 78)
        print('Does device work scale with element count?')
        print('  %-20s %s ms of device work a step'
              % (lo['mesh'], fmt(a, 3)))
        print('  %-20s %s ms of device work a step'
              % (hi['mesh'], fmt(b, 3)))
        print('  %.2fx the device work for %.2fx the elements, and no '
              'repeat pairing' % (ratio, tets))
        print('  gives more than %.2fx or less than %.2fx.' % (r_hi, r_lo))
        print()
        print('  Proportional device work would give %.2fx. A ratio near 1'
              % tets)
        print('  instead means most device time does not depend on element')
        print('  count, which is what per-launch cost looks like.')
        bench.record_event('device_scaling',
                           small_mesh=lo['mesh'], large_mesh=hi['mesh'],
                           device_ms_small=d_lo, device_ms_large=d_hi,
                           device_ms_small_stats=a, device_ms_large_stats=b,
                           device_work_ratio=ratio,
                           device_work_ratio_max=r_hi,
                           device_work_ratio_min=r_lo,
                           element_count_ratio=tets,
                           proportional_would_give=tets,
                           repeats=min(a['n'], b['n']))

    bench.flush()
    if bench.json_path():
        print()
        print('Run log written: %s' % bench.json_path())


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--meshes', nargs='+',
                   default=['liver-smooth', '_bunny_jacobson'],
                   help='meshes to probe, smallest first')
    p.add_argument('--repeats', type=int, default=5,
                   help='full measurements per mesh, in either mode; the '
                        'range comes from these, so fewer than three is '
                        'not worth reporting')
    p.add_argument('--cg_iters', type=int, default=25,
                   help='the BENCHMARK cap and the SOFA parity value; the '
                        'delivered interactive default is 20')
    p.add_argument('--iters_sweep', type=int, nargs='+',
                   default=[5, 10, 15, 20, 25, 30, 40])
    p.add_argument('--warmup', type=int, default=40)
    p.add_argument('--steps', type=int, default=120,
                   help='timed steps per cg_iters value')
    p.add_argument('--drain_steps', type=int, default=200)
    p.add_argument('--floor_reps', type=int, default=2000)
    p.add_argument('--bench-json', dest='bench_json', default=None,
                   help='run log path; one is chosen for you if omitted')
    p.add_argument('--no-log', action='store_true',
                   help='do not write a run log (not recommended)')
    p.add_argument('--kernel-profile', dest='kernel_profile',
                   action='store_true',
                   help='measure DEVICE time per kernel instead of the '
                        'timed phases. Enables Taichi kernel_profiler, '
                        'which roughly halves fps, so this mode writes to '
                        'runs/kernel_profile.json and never to the '
                        'dispatch log')
    p.add_argument('--profile-kernels', dest='_profile_kernels',
                   action='store_true',
                   help=argparse.SUPPRESS)
    p.add_argument('--profile_steps', type=int, default=300,
                   help='steps to profile per mesh in --kernel-profile mode')
    args = p.parse_args()

    if args.kernel_profile:
        run_kernel_profile(args)
        return

    per_mesh = args.repeats * (len(args.iters_sweep) * args.steps
                               + args.drain_steps) + args.warmup
    print('Dispatch probe on the delivered solver.')
    print('%d meshes x %d repeats = about %s timed steps, plus '
          'tetrahedralisation and JIT.' % (len(args.meshes), args.repeats,
                                           format(per_mesh * len(args.meshes),
                                                  ',')))
    print('Expect four to six minutes at the defaults.')
    if bench.json_path():
        print('Run log: %s' % bench.json_path())
        print('Written after every repeat, so an interrupted run still '
              'leaves everything measured up to that point.')
    else:
        print('NO RUN LOG. Results will exist only in this terminal.')
    print()

    ti.init(arch=ti.gpu)
    bench.record_params(probe='dispatch_split', repeats=args.repeats,
                        cg_iters=args.cg_iters,
                        iters_sweep=list(args.iters_sweep),
                        steps_per_point=args.steps, warmup=args.warmup,
                        drain_steps=args.drain_steps,
                        floor_reps=args.floor_reps,
                        meshes=list(args.meshes),
                        sim_params=dict(SIM_PARAMS))

    done = [probe_mesh(name, args) for name in args.meshes]

    # ---- the comparison that settles it ------------------------------
    print('=' * 78)
    print('VERDICT')
    print('=' * 78)
    for m in done:
        s = m['summary']
        print('%-20s %9s tets   %d calls/step'
              % (m['mesh'], format(m['n_tets'], ','), m['calls_per_step']))
        print('    step at cg_iters   %s' % fmt(s['step_at_nominal_ms'], 3))
        print('    per iteration      %s' % fmt(s['ms_per_iteration'], 4))
        print('    drain ms/step      %s' % fmt(s['drain_ms_per_step'], 4))
        print('    dispatch share     %.1f %%' % s['dispatch_share_pct'])

    if len(done) >= 2:
        lo, hi = done[0], done[-1]
        a = lo['summary']['ms_per_iteration']
        b = hi['summary']['ms_per_iteration']
        ratio = b['median'] / a['median']
        tets = hi['n_tets'] / lo['n_tets']
        # Do the two meshes' iteration costs even differ? With ranges in
        # hand this is answerable, where two point values could not
        # settle it.
        overlap = not (b['max'] < a['min'] or a['max'] < b['min'])
        print()
        print('Marginal cost of one CG iteration, %s against %s:'
              % (hi['mesh'], lo['mesh']))
        print('    %s' % fmt(b, 4))
        print('    %s' % fmt(a, 4))
        print('    ratio of medians %.3f, for %.1fx the elements' %
              (ratio, tets))
        print('    ranges %s' % ('OVERLAP, so the two are not '
                                 'distinguishable at this sample size'
                                 if overlap else
                                 'are DISJOINT, so the difference is real'))
        print('    An iteration whose cost is set by arithmetic would scale')
        print('    with the element count. %.3f against %.1f is the answer.'
              % (ratio, tets))
        bench.record_event('verdict', iteration_cost_ratio=float(ratio),
                           element_count_ratio=float(tets),
                           ranges_overlap=bool(overlap),
                           small_mesh=lo['mesh'], large_mesh=hi['mesh'],
                           ms_per_iteration_small=a,
                           ms_per_iteration_large=b)

    bench.flush()
    if bench.json_path():
        print()
        print('Run log written: %s' % bench.json_path())


if __name__ == '__main__':
    main()
