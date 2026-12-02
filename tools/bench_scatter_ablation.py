"""Is the atomic scatter what the stiffness product costs?

`probe_dispatch.py --kernel-profile` measured where device time goes and
answered it at the granularity of a kernel launch: the one loop over
tetrahedra inside `_cg_iter` is 29 per cent of device time on the liver
and 55 per cent on the bunny, and the only one of that kernel's twelve
tasks whose cost depends on element count. (Not the only one in the
solver: `_matmul` and `_get_force` hold the same loop and scale the same
way, which corroborates the identification rather than spoiling it, since
`_matmul` inlines the same ti.func.) That is a fact about a launch.

It is NOT a fact about the atomic adds inside the launch, and the two
have been conflated in this project before. The loop does four things:
it gathers four vertex vectors through the `_tets` indirection, forms the
3x3 of velocity differences, evaluates the per-element tangent, and then
performs twelve atomic adds into vertex rows that neighbouring elements
share. A GPU timer times launches, not instructions, so no profiler run
can divide that total. The only instrument that can is an ablation:
build variants of the same loop differing in exactly one property, and
subtract.

THE VARIANTS. All four call the DELIVERED `_tet_jacobian` on the
DELIVERED fields of a real `_FEMSimulator`, so the arithmetic is
identical by construction rather than by re-derivation. Only the write
at the end differs.

  A  scatter_atomic      `+=` into `_mul_ans[verts[u]][d]`, which Taichi
                         lowers to an atomic. This is the delivered code.
  B  scatter_plain       the same addresses, written as an explicit load
                         and store, which Taichi does not make atomic.
                         Same traffic, same arithmetic, no atomicity.
  C  scatter_coalesced   load and store to a PER-ELEMENT slot, so no two
                         threads share an address and consecutive threads
                         touch consecutive words. Same traffic, same
                         arithmetic, no contention.
  D  scatter_absent      the twelve values summed into one float per
                         element. Gather plus arithmetic and nothing else.

  A - B  is what atomicity costs, at identical addresses and traffic.
  B - C  is what scattered addressing costs, at identical atomicity.
  C - D  is what the twelve-float coalesced write costs.
  D      is the gather and the tangent, which no change to the scatter
         can remove.

WHAT A - B DOES AND DOES NOT SEPARATE. On NVIDIA hardware a global
atomic is performed in L2 and bypasses L1, while B's load may hit L1, so
A - B carries both the atomicity and the cache path the atomic forces.
It is therefore an UPPER BOUND on the cost of atomicity, which makes a
small result conclusive and a large one suggestive. Stated here because
it has to be stated wherever the number is used.

THE SELF-CHECK, which is the reason to trust variant B at all. B races:
concurrent read-modify-writes to one address lose updates. So B MUST
disagree with A by much more than A disagrees with itself, and the run
checks exactly that. If B agrees with A, Taichi kept the update atomic,
B is not the variant it claims to be, and the whole measurement is void.
The run says so in those words rather than reporting a time.

HOW THE SUBTRACTION IS DONE, which matters more here than the sample
size. The gaps are a few hundredths of a millisecond against a kernel of
a fifth of one, so they are the one quantity in this measurement small
enough for GPU clock drift to swamp. Three things follow and all three
are implemented.

  - Each variant's figure for one round is the mean of several hundred
    back-to-back launches, read from the profiler's device-side total.
  - The four variants run ROUND-ROBIN, and each round's differences are
    formed WITHIN that round before anything is summarised across
    rounds. Subtracting two medians instead would carry the drift
    between rounds straight into the gap.
  - A warm block of untimed launches precedes the first round, because
    one compile launch per variant does not bring the clocks out of
    idle and a first round measured at a lower boost state would land
    entirely in the differences.

The verdict then quotes the WORST paired round rather than the median
one, since the question is how large atomicity could be rather than what
it probably is.

    python tools/bench_scatter_ablation.py
    python tools/bench_scatter_ablation.py --repeats 9
    python tools/bench_scatter_ablation.py --meshes _bunny_jacobson

About three minutes for two meshes at the defaults, most of it
tetrahedralisation. Taichi's kernel_profiler is on, so wall-clock
figures from this process mean nothing and none are reported: every
timing here is device time from the profiler's own CUDA events.
"""
import sys
from pathlib import Path

# Both of these must precede the tetcut import: ti.init reads the
# profiling flag out of argv, and bench_utils reads the log path.
_RUNS = Path(__file__).resolve().parents[2] / 'thesis-report' / 'runs'
DEFAULT_LOG = str(_RUNS / 'scatter_ablation.json')
if '--profile-kernels' not in sys.argv:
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

import tetcut                                                # noqa: E402
from tetcut import bench_utils as bench                      # noqa: E402
from tetcut.meshing.build import build_tetrahedral           # noqa: E402
from tetcut.assets import models_path                        # noqa: E402
from tetcut.methods.simulation_method import FEMMethod       # noqa: E402

# Same meshes and same material as probe_dispatch.py, so a figure here is
# comparable with one there rather than nearly comparable.
MESH_CONFIG = {
    'sphere':           None,
    'liver-smooth':     3500,
    'cow':              None,
    'teapot':           None,
    '_bunny_jacobson':  15000,
}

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

# The four variants, in the order they are reported, with what the gap to
# the next one measures.
VARIANTS = [
    ('scatter_atomic',    'A  atomic scatter (DELIVERED)'),
    ('scatter_plain',     'B  same addresses, non-atomic'),
    ('scatter_coalesced', 'C  per-element slot, coalesced'),
    ('scatter_absent',    'D  no scatter: gather + tangent only'),
]
GAPS = [
    # The chain, each link one property apart.
    ('scatter_atomic', 'scatter_plain', 'atomicity (UPPER BOUND)'),
    ('scatter_plain', 'scatter_coalesced', 'scattered addressing'),
    ('scatter_coalesced', 'scatter_absent', 'the 12-float write'),
    # Two totals against the delivered variant. A - C is the one that
    # says what could be WON: C is the most favourable write of the same
    # twelve values per element, private and coalesced, so whatever A
    # exceeds it by is all that any rewrite of the scatter could recover.
    ('scatter_atomic', 'scatter_coalesced', 'delivered vs ideal write'),
    ('scatter_atomic', 'scatter_absent', 'the whole scatter'),
]

# Copied from probe_dispatch.PROF_ROW rather than imported, because
# importing that module runs its argv sniffing and its own log choice.
PROF_ROW = re.compile(
    r'\[\s*([\d.]+)\s*%\s+([\d.]+)\s*s\s+(\d+)x\s*\|'
    r'\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*ms\]\s*(\S+)')


def profiled_ms(name, launches):
    """Total and per-launch device ms for the kernel called `name`.

    Sums every row whose mangled name carries `name`, because a kernel
    may be split into more than one device task and all of them are its
    cost. Returns None if the table held no such row, which must be
    reported rather than silently read as zero.
    """
    buf = _io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ti.profiler.print_kernel_profiler_info()
    except Exception as exc:                                # pragma: no cover
        return None, 'capture failed: %s' % exc
    text = buf.getvalue()
    total = 0.0
    calls = 0
    rows = 0
    for m in PROF_ROW.finditer(text):
        if name in m.group(7):
            total += float(m.group(2)) * 1e3
            calls = max(calls, int(m.group(3)))
            rows += 1
    if not rows:
        return None, text
    return {'total_ms': total, 'avg_ms': total / launches,
            'device_tasks': rows, 'profiler_calls': calls}, text


def stats(values):
    """Median with the range it came from. Same convention as the probe."""
    v = sorted(float(x) for x in values)
    n = len(v)
    med = v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])
    # abs() on the denominator because these are also used on paired
    # DIFFERENCES, which can be negative, and a spread is a magnitude.
    # Without it a gap of -0.042 reports a spread of -23.8 per cent.
    return {'median': med, 'min': v[0], 'max': v[-1], 'n': n,
            'spread_pct': (v[-1] - v[0]) / abs(med) * 100.0 if med else 0.0}


@ti.data_oriented
class Variants:
    """Four forms of `_cg_iter`'s tetrahedron loop over one real solver.

    Every kernel here holds exactly ONE top-level loop, so Taichi emits
    one device task per variant and the profiler's rows are
    unambiguous. Every one of them gathers through `sim._tets`, reads
    `sim._p`, and calls `sim._tet_jacobian`, which is the same ti.func
    the delivered solver inlines. Nothing is reimplemented.
    """

    def __init__(self, sim):
        self.sim = sim
        n_t = max(int(sim._n_tets), 1)
        # Per-element destination for variant C and the sink for D.
        # Sized to the active element count: this bench never cuts, so
        # there is no reason to carry the simulator's growth capacity.
        self.out = ti.Matrix.field(4, 3, dtype=ti.f32, shape=n_t)
        self.sink = ti.field(dtype=ti.f32, shape=n_t)

    # -- A: the delivered write -----------------------------------------
    @ti.kernel
    def scatter_atomic(self, dt: ti.f32, n_t: ti.i32):
        for c in range(n_t):
            verts = self.sim._tets[c]
            dv = ti.Matrix.zero(ti.f32, 3, 3)
            for i in ti.static(range(3)):
                for j in ti.static(range(3)):
                    dv[i, j] = (self.sim._p[verts[i]][j]
                                - self.sim._p[verts[3]][j])
            acc = self.sim._tet_jacobian(c, dv, dt)
            for u in ti.static(range(4)):
                for d in ti.static(range(3)):
                    # `+=` on a global inside a parallel loop: Taichi
                    # lowers this to an atomic add.
                    self.sim._mul_ans[verts[u]][d] += acc[u, d]

    # -- B: the same addresses, not atomic ------------------------------
    @ti.kernel
    def scatter_plain(self, dt: ti.f32, n_t: ti.i32):
        for c in range(n_t):
            verts = self.sim._tets[c]
            dv = ti.Matrix.zero(ti.f32, 3, 3)
            for i in ti.static(range(3)):
                for j in ti.static(range(3)):
                    dv[i, j] = (self.sim._p[verts[i]][j]
                                - self.sim._p[verts[3]][j])
            acc = self.sim._tet_jacobian(c, dv, dt)
            for u in ti.static(range(4)):
                for d in ti.static(range(3)):
                    # Spelled out as a load, an add and a store, which is
                    # NOT an atomic read-modify-write. The updates race
                    # and the answer comes out wrong; that wrongness is
                    # what the correctness check below requires to see.
                    old = self.sim._mul_ans[verts[u]][d]
                    self.sim._mul_ans[verts[u]][d] = old + acc[u, d]

    # -- C: no two threads share an address -----------------------------
    @ti.kernel
    def scatter_coalesced(self, dt: ti.f32, n_t: ti.i32):
        for c in range(n_t):
            verts = self.sim._tets[c]
            dv = ti.Matrix.zero(ti.f32, 3, 3)
            for i in ti.static(range(3)):
                for j in ti.static(range(3)):
                    dv[i, j] = (self.sim._p[verts[i]][j]
                                - self.sim._p[verts[3]][j])
            acc = self.sim._tet_jacobian(c, dv, dt)
            for u in ti.static(range(4)):
                for d in ti.static(range(3)):
                    # Read and write kept, so the only difference from B
                    # is WHERE: element c's own slot, consecutive across
                    # neighbouring threads.
                    old = self.out[c][u, d]
                    self.out[c][u, d] = old + acc[u, d]

    # -- D: the floor ---------------------------------------------------
    @ti.kernel
    def scatter_absent(self, dt: ti.f32, n_t: ti.i32):
        for c in range(n_t):
            verts = self.sim._tets[c]
            dv = ti.Matrix.zero(ti.f32, 3, 3)
            for i in ti.static(range(3)):
                for j in ti.static(range(3)):
                    dv[i, j] = (self.sim._p[verts[i]][j]
                                - self.sim._p[verts[3]][j])
            acc = self.sim._tet_jacobian(c, dv, dt)
            # Summed to one float so the tangent cannot be eliminated as
            # dead code, with a single coalesced write per element.
            s = 0.0
            for u in ti.static(range(4)):
                for d in ti.static(range(3)):
                    s += acc[u, d]
            self.sink[c] = s


def correctness_check(var, sim, dt, n_t, mesh):
    """Confirm variant B really is non-atomic, by its wrongness.

    A against itself gives the f32 noise an atomic scatter already has,
    since the order elements land in is not fixed. A against B must be
    very much larger than that. If it is not, B was compiled atomic and
    nothing measured here means anything.
    """
    def run(fn):
        sim._mul_ans.fill(0.0)
        fn(dt, n_t)
        ti.sync()
        return sim._mul_ans.to_numpy()[:sim._n_verts].copy()

    a1 = run(var.scatter_atomic)
    a2 = run(var.scatter_atomic)
    b = run(var.scatter_plain)
    scale = float(np.abs(a1).max()) or 1.0
    noise = float(np.abs(a1 - a2).max()) / scale
    diff = float(np.abs(a1 - b).max()) / scale
    lost = int((np.abs(a1 - b) > 1e-6 * scale).sum())
    ok = diff > max(100.0 * noise, 1e-4)
    print('  CHECK that B is really non-atomic:')
    print('    A vs A   %.3e   (atomic order, relative to the largest row)'
          % noise)
    print('    A vs B   %.3e   over %s of %s components'
          % (diff, format(lost, ','), format(a1.size, ',')))
    if ok:
        print('    B loses updates, so it is not atomic. Measurement '
              'stands.')
    else:
        print('    B AGREES WITH A. Taichi kept the update atomic, so B '
              'is not')
        print('    the variant it claims to be and NOTHING below '
              'separates')
        print('    atomicity from anything else. Do not use these '
              'figures.')
    bench.record_event('ablation_check', mesh=mesh,
                       atomic_order_noise_rel=noise, a_vs_b_rel=diff,
                       components_differing=lost,
                       components_total=int(a1.size),
                       b_is_non_atomic=bool(ok))
    return ok


def time_variant(var, dt, n_t, name, launches, mesh):
    """Device ms for one variant, over `launches` back-to-back calls."""
    fn = getattr(var, name)
    ti.sync()
    ti.profiler.clear_kernel_profiler_info()
    for _ in range(launches):
        fn(dt, n_t)
    ti.sync()
    got, text = profiled_ms(name, launches)
    if got is None:
        print('    %-34s NO PROFILER ROW; verbatim text in the log' % name)
        bench.record_event('ablation_missing_row', mesh=mesh,
                           variant=name, profiler_text=text)
        return None
    return got


def ablate_mesh(name, args):
    print('=' * 78)
    print('%s   [SCATTER ABLATION]' % name)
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

    method = FEMMethod(cg_iters=args.cg_iters, sliver_vol_threshold=1e-5,
                       progressive_cut=True)
    method.initialize(tet_mesh, SIM_PARAMS)
    sim = method._simulator
    dt = float(method.time_step)
    n_t_active = int(sim._n_tets)
    bench.record_event('mesh', mesh=name, n_verts=n_v, n_tets=n_t,
                       n_tets_active=n_t_active, mode='scatter_ablation')

    # Real state in the fields rather than zeros: a few steps leave `_p`
    # holding an actual CG search direction and `_B`, `_W` the realised
    # element quantities. Contention does not depend on the values, but
    # measuring the delivered kernel on data it would never see is the
    # kind of nearly-faithful that this project keeps paying for.
    damping = float(method._params.get('damping', 1.0))
    v_max = float(method._params.get('v_max', 10.0))
    for _ in range(10):
        sim.step(dt, damping=damping, v_max=v_max, cg_iters=args.cg_iters)
    ti.sync()

    var = Variants(sim)
    # Compile all four before anything is timed, or the first repeat
    # carries JIT.
    for vname, _ in VARIANTS:
        getattr(var, vname)(dt, n_t_active)
    ti.sync()

    ok = correctness_check(var, sim, dt, n_t_active, name)
    print()

    # Untimed warm block: one compile launch each is not enough to bring
    # the GPU clocks up out of idle, and a first round measured at a
    # lower boost state would land entirely in the differences.
    print('  warming the clocks, %d untimed launches per variant'
          % args.launches, flush=True)
    for vname, _ in VARIANTS:
        fn = getattr(var, vname)
        for _ in range(args.launches):
            fn(dt, n_t_active)
    ti.sync()

    # Round-robin, and every round records all four variants, because the
    # subtraction happens WITHIN a round. See the paired block below.
    rounds = []
    for rep in range(1, args.repeats + 1):
        print('  round %d of %d, %d launches per variant'
              % (rep, args.repeats, args.launches), flush=True)
        this = {}
        for vname, _ in VARIANTS:
            got = time_variant(var, dt, n_t_active, vname,
                               args.launches, name)
            if got is not None:
                this[vname] = got['avg_ms']
                bench.record_event('ablation_variant', mesh=name, rep=rep,
                                   variant=vname, launches=args.launches,
                                   **got)
        rounds.append(this)
        bench.flush()

    summary = {}
    for vname, _ in VARIANTS:
        vals = [r[vname] for r in rounds if vname in r]
        if vals:
            summary[vname] = stats(vals)

    print()
    print('  DEVICE ms per launch, median [min, max] over %d rounds of %d:'
          % (len(rounds), args.launches))
    for vname, label in VARIANTS:
        s = summary.get(vname)
        if s is None:
            print('    %-34s not measured' % label)
            continue
        print('    %-34s %7.4f [%7.4f, %7.4f]  %4.1f%%'
              % (label, s['median'], s['min'], s['max'], s['spread_pct']))

    base = summary.get('scatter_atomic')
    print()
    print('  PAIRED DIFFERENCES. Each round\'s variants are subtracted')
    print('  from each other BEFORE being summarised, so whatever the')
    print('  clock was doing in a round cancels out of that round\'s')
    print('  difference. Subtracting two medians instead would carry the')
    print('  drift between rounds into the gap, which is the one quantity')
    print('  here small enough for drift to swamp.')
    gaps = {}
    for hi, lo, what in GAPS:
        diffs = [r[hi] - r[lo] for r in rounds if hi in r and lo in r]
        if not diffs:
            continue
        s = stats(diffs)
        den = base['median'] if base and base['median'] else 0.0
        pct = 100.0 * s['median'] / den if den else 0.0
        pct_max = 100.0 * s['max'] / den if den else 0.0
        gaps[what] = {'ms': s['median'], 'ms_stats': s,
                      'pct_of_kernel': pct, 'pct_of_kernel_max': pct_max,
                      'paired_rounds': s['n']}
        print('    %-26s %+8.4f [%+8.4f, %+8.4f] ms' % (what, s['median'],
                                                        s['min'], s['max']))
        print('    %-26s %+6.1f %% of the kernel, at most %+.1f %%'
              % ('', pct, pct_max))
    floor = summary.get('scatter_absent')
    if base and floor:
        pct = 100.0 * floor['median'] / base['median']
        gaps['gather and tangent'] = {'ms': floor['median'],
                                      'ms_stats': floor,
                                      'pct_of_kernel': pct,
                                      'pct_of_kernel_max': pct}
        print('    %-26s %8.4f ms  %6.1f %% of the kernel'
              % ('gather and tangent', floor['median'], pct))

    bench.record_event('ablation_summary', mesh=name, n_tets=n_t,
                       n_tets_active=n_t_active, repeats=args.repeats,
                       launches=args.launches, b_is_non_atomic=bool(ok),
                       variants=summary, gaps=gaps)
    print()
    return {'mesh': name, 'n_tets': n_t, 'summary': summary, 'gaps': gaps,
            'check_ok': ok}


def verdict(done):
    print('=' * 78)
    print('VERDICT: is the atomic scatter the majority of this kernel?')
    print('=' * 78)
    if not done:
        print('Nothing measured.')
        return
    for m in done:
        g = m['gaps'].get('atomicity (UPPER BOUND)')
        s = m['summary'].get('scatter_atomic')
        if g is None or s is None:
            print('%-20s not measured' % m['mesh'])
            continue
        # 25 launches of this loop a step at the benchmark cg_iters, one
        # per CG iteration, which is what turns a per-launch figure into
        # a share of a step.
        # The WORST paired round, not the median one: the question is how
        # large atomicity could be, so the verdict takes the largest gap
        # any round admitted and then only claims "at most".
        worst = g['pct_of_kernel_max']
        print('%-20s %9s tets   kernel %.4f ms/launch'
              % (m['mesh'], format(m['n_tets'], ','), s['median']))
        print('    atomicity %.1f %% of the kernel at the median round, '
              'and no' % g['pct_of_kernel'])
        print('    round put it above %.1f %% (%.4f ms of %.4f).'
              % (worst, g['ms_stats']['max'], s['median']))
        if not m['check_ok']:
            print('    VOID: the non-atomic variant was not non-atomic.')
        elif g['ms_stats']['max'] < 0.0:
            # Every round came out negative: the atomic form is faster
            # than the same scatter written non-atomically. An atomic add
            # with no return value is one fire-and-forget instruction
            # performed in L2, where a load, an add and a store is two
            # memory instructions with a dependency between them that
            # the warp has to wait on. So atomicity is not a cost here
            # at all and removing it would make the kernel slower.
            print('    So atomicity costs NOTHING here: it is NEGATIVE in')
            print('    every round. The non-atomic form of the same')
            print('    scatter is slower, because a load-add-store is two')
            print('    dependent memory instructions where an atomic add')
            print('    is one that nothing waits on.')
        elif g['pct_of_kernel'] >= 50.0:
            print('    So the atomics ARE the majority of this kernel.')
        elif worst >= 50.0:
            print('    So the median round says minority and the worst')
            print('    round says majority. NOT SETTLED: run more rounds.')
        elif worst >= 20.0:
            print('    So the atomics are a substantial minority, not the')
            print('    majority. "Where GPU time goes" is not supportable.')
        else:
            print('    So the atomics are NOT what this kernel costs. The')
            print('    cost is the gather and the tangent arithmetic.')
    print()
    print('Two reasons these are upper bounds rather than figures. An')
    print('atomic is performed in L2 and bypasses L1, so A - B carries the')
    print('cache path as well as the atomicity. And the verdict quotes the')
    print('worst paired round rather than the median one. A small figure')
    print('here is therefore conclusive and a large one is suggestive.')
    if bench.json_path():
        print()
        print('Run log written: %s' % bench.json_path())


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--meshes', nargs='+',
                   default=['liver-smooth', '_bunny_jacobson'],
                   help='meshes to ablate, smallest first')
    p.add_argument('--repeats', type=int, default=5,
                   help='round-robin rounds over the four variants. The '
                        'differences are formed WITHIN a round and then '
                        'summarised across rounds, so this is the sample '
                        'size of every gap reported')
    p.add_argument('--launches', type=int, default=500,
                   help='back-to-back launches of one variant per round; '
                        'one round of one variant is their mean')
    p.add_argument('--cg_iters', type=int, default=25,
                   help='only to warm the solver and fill the fields; the '
                        'ablation launches the loop directly')
    p.add_argument('--bench-json', dest='bench_json', default=None,
                   help='run log path; one is chosen for you if omitted')
    p.add_argument('--no-log', action='store_true',
                   help='do not write a run log (not recommended)')
    p.add_argument('--profile-kernels', dest='_profile_kernels',
                   action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()

    print('Scatter ablation on the delivered stiffness product.')
    print('Four variants of one loop, differing only in the write, over')
    print('the real fields and the real _tet_jacobian. Timings are DEVICE')
    print('time from the kernel profiler; no wall-clock figure from this')
    print('process means anything, and none is reported.')
    print('%d meshes x (1 warm + %d timed) rounds x 4 variants x %d '
          'launches' % (len(args.meshes), args.repeats, args.launches))
    print('= %s launches. Differences are paired within a round, so %d is'
          % (format(len(args.meshes) * (args.repeats + 1) * 4
                    * args.launches, ','), args.repeats))
    print('the sample size of every gap reported.')
    if bench.json_path():
        print('Run log: %s' % bench.json_path())
    else:
        print('NO RUN LOG. Results will exist only in this terminal.')
    print()

    # NO ti.init HERE. `tetcut/__init__.py` has already run it with
    # kernel_profiler=PROFILE_KERNELS, and a second ti.init resets the
    # runtime and silently turns the profiler back off, which would leave
    # every timing below reading zero with no error anywhere.
    if not tetcut.PROFILE_KERNELS:
        print('The kernel profiler is OFF, so there is nothing to read.')
        print('This script adds --profile-kernels to argv before importing')
        print('tetcut; if you see this, that stopped working.')
        return

    bench.record_params(probe='scatter_ablation', meshes=list(args.meshes),
                        repeats=args.repeats, launches=args.launches,
                        cg_iters=args.cg_iters,
                        variants=[v for v, _ in VARIANTS],
                        sim_params=dict(SIM_PARAMS))

    done = []
    for name in args.meshes:
        try:
            done.append(ablate_mesh(name, args))
        except Exception as exc:
            print('  FAILED on %s: %s' % (name, exc))
            bench.record_event('ablation_failed', mesh=name, error=str(exc))
        bench.flush()

    verdict(done)
    bench.flush()


if __name__ == '__main__':
    main()
