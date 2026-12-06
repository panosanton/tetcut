"""Does fusing Taichi kernels into one Python call actually pay? Yes, 2.5x.

This is the standalone evidence behind the fused `_cg_iter` in
tetcut/fem/simulator.py. It imports taichi and nothing of ours, so the result
cannot be an artifact of our solver.

The claim under test is that the FEM step is bound by per-Python-call kernel
dispatch rather than by GPU work, so merging four kernels into one kernel
holding the same four top-level loops should cut the step time sharply, and
should pay LESS as the arrays grow and real GPU work starts to dominate.

Measured (RTX 4060 Laptop, 25 iterations/step), n = 41,691:

    form        calls/step   ms/step
    unfused            100    19.608
    fused               25     7.507
    unroll 5             5     4.282

which fits  step = 3.47 ms + 0.161 ms per Python kernel call  to three
figures, and at n = 1,000,000 all three converge on 1.27x because the GPU
finally becomes the bound. Applying the fused form to the real solver gave
2.06x on both the liver and the bunny, 35 -> 73 fps at 170,424 tets.

The four kernels mirror tetcut's PCG body, scalar statements included, since
those are what make Taichi split a kernel into serial sub-kernels:

    1. matmul-ish   Ap = diag*p + neighbour coupling
    2. dot          scal[1] = p . Ap                 (reduction)
    3. update step  alpha = scal[0]/scal[1]; v += alpha*p; r -= alpha*Ap;
                    z = r/diag; scal[2] = r . z       (scalar + reduction)
    4. update p     beta = scal[2]/scal[0]; p = z + beta*p; scal[0] = scal[2]

Correctness is checked first: fused and unfused must leave identical fields,
which also demonstrates that successive top-level loops inside one kernel are
ordered.

    python tools/bench_kernel_fusion.py
    python tools/bench_kernel_fusion.py --iters 25 --steps 200
"""
import argparse
import time

import numpy as np
import taichi as ti

import os
_PROF = os.environ.get('FUSION_PROFILE') == '1'
ti.init(arch=ti.gpu, default_fp=ti.f32, log_level=ti.WARN,
        kernel_profiler=_PROF, offline_cache=True)

NMAX = 1 << 21

p = ti.Vector.field(3, ti.f32, NMAX)
Ap = ti.Vector.field(3, ti.f32, NMAX)
v = ti.Vector.field(3, ti.f32, NMAX)
r = ti.Vector.field(3, ti.f32, NMAX)
z = ti.Vector.field(3, ti.f32, NMAX)
diag = ti.field(ti.f32, NMAX)
scal = ti.field(ti.f32, 4)


@ti.kernel
def seed(n: ti.i32):
    for i in range(n):
        f = ti.cast(i, ti.f32)
        p[i] = ti.Vector([ti.sin(f), ti.cos(f), ti.sin(0.5 * f)])
        v[i] = ti.Vector([0.0, 0.0, 0.0])
        r[i] = p[i]
        z[i] = p[i]
        diag[i] = 2.0 + 0.5 * ti.sin(f)
    scal[0] = 1.0
    scal[1] = 1.0
    scal[2] = 1.0


# --------------------------------------------------------------------------
# unfused: four kernels, four Python calls per iteration
# --------------------------------------------------------------------------

@ti.kernel
def u_matmul(n: ti.i32):
    for i in range(n):
        j = (i + 1) % n
        k = (i + n - 1) % n
        Ap[i] = diag[i] * p[i] - 0.25 * (p[j] + p[k])


@ti.kernel
def u_dot(n: ti.i32):
    d = 0.0
    for i in range(n):
        d += p[i].dot(Ap[i])
    scal[1] = d


@ti.kernel
def u_step(n: ti.i32):
    alpha = scal[0] / ti.max(scal[1], 1e-30)
    rz = 0.0
    for i in range(n):
        v[i] += alpha * p[i]
        r_i = r[i] - alpha * Ap[i]
        z_i = r_i / ti.max(diag[i], 1e-30)
        r[i] = r_i
        z[i] = z_i
        rz += r_i.dot(z_i)
    scal[2] = rz


@ti.kernel
def u_updp(n: ti.i32):
    beta = scal[2] / ti.max(scal[0], 1e-30)
    for i in range(n):
        p[i] = z[i] + beta * p[i]
    scal[0] = scal[2]


# --------------------------------------------------------------------------
# fused: one kernel, one Python call per iteration, same four top-level loops
# --------------------------------------------------------------------------

@ti.kernel
def fused(n: ti.i32):
    for i in range(n):
        j = (i + 1) % n
        k = (i + n - 1) % n
        Ap[i] = diag[i] * p[i] - 0.25 * (p[j] + p[k])

    d = 0.0
    for i in range(n):
        d += p[i].dot(Ap[i])
    scal[1] = d

    alpha = scal[0] / ti.max(scal[1], 1e-30)
    rz = 0.0
    for i in range(n):
        v[i] += alpha * p[i]
        r_i = r[i] - alpha * Ap[i]
        z_i = r_i / ti.max(diag[i], 1e-30)
        r[i] = r_i
        z[i] = z_i
        rz += r_i.dot(z_i)
    scal[2] = rz

    beta = scal[2] / ti.max(scal[0], 1e-30)
    for i in range(n):
        p[i] = z[i] + beta * p[i]
    scal[0] = scal[2]


# --------------------------------------------------------------------------
# unrolled: U iterations inside ONE kernel, so one Python call covers U
# iterations. Legal because the count is a compile-time constant; a runtime
# loop count cannot work, since Taichi parallelises the OUTERMOST for and a
# serial outer loop would serialise the inner ones too.
# --------------------------------------------------------------------------

_U = int(os.environ.get('FUSION_UNROLL', '5'))


@ti.kernel
def fused_u(n: ti.i32):
    for _ in ti.static(range(_U)):
        for i in range(n):
            j = (i + 1) % n
            k = (i + n - 1) % n
            Ap[i] = diag[i] * p[i] - 0.25 * (p[j] + p[k])

        d = 0.0
        for i in range(n):
            d += p[i].dot(Ap[i])
        scal[1] = d

        alpha = scal[0] / ti.max(scal[1], 1e-30)
        rz = 0.0
        for i in range(n):
            v[i] += alpha * p[i]
            r_i = r[i] - alpha * Ap[i]
            z_i = r_i / ti.max(diag[i], 1e-30)
            r[i] = r_i
            z[i] = z_i
            rz += r_i.dot(z_i)
        scal[2] = rz

        beta = scal[2] / ti.max(scal[0], 1e-30)
        for i in range(n):
            p[i] = z[i] + beta * p[i]
        scal[0] = scal[2]


def run_unrolled(n, iters):
    for _ in range(iters // _U):
        fused_u(n)

def run_unfused(n, iters):
    for _ in range(iters):
        u_matmul(n)
        u_dot(n)
        u_step(n)
        u_updp(n)


def run_fused(n, iters):
    for _ in range(iters):
        fused(n)


def check(n, iters):
    """Both forms must leave identical fields, or the comparison is void."""
    seed(n)
    run_unfused(n, iters)
    a = (v.to_numpy()[:n], p.to_numpy()[:n], scal.to_numpy().copy())
    seed(n)
    run_fused(n, iters)
    b = (v.to_numpy()[:n], p.to_numpy()[:n], scal.to_numpy().copy())
    worst = 0.0
    for x, y in zip(a, b):
        denom = max(float(np.abs(x).max()), 1e-30)
        worst = max(worst, float(np.abs(x - y).max()) / denom)
    return worst


def timed(fn, n, iters, steps):
    fn(n, iters)                       # compile
    ti.sync()
    t0 = time.perf_counter()
    for _ in range(steps):
        fn(n, iters)
    t1 = time.perf_counter()
    ti.sync()
    t2 = time.perf_counter()
    return (t1 - t0) / steps * 1e3, (t2 - t1) / steps * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=25,
                    help='CG iterations per step (tetcut uses 25)')
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--sizes', type=int, nargs='*',
                    default=[1_000, 5_536, 41_691, 200_000, 1_000_000],
                    help='array lengths; 5,536 and 41,691 are the liver and '
                         'bunny vertex counts')
    args = ap.parse_args()

    print('iters/step = %d, steps = %d' % (args.iters, args.steps))
    print('calls/step: unfused %d, fused %d\n'
          % (4 * args.iters, args.iters))

    print('verifying the two forms agree ...')
    for n in args.sizes:
        print('  n = %9d   worst relative difference %.3e' % (n, check(n, 5)))

    print('\n%10s | %-22s | %-22s | %-7s | %-8s | %s'
          % ('n', 'unfused enq/drain ms', 'fused enq/drain ms',
             'speedup', 'unroll%d' % _U, 'speedup'))
    print('-' * 100)
    for n in args.sizes:
        seed(n)
        ue, ud = timed(run_unfused, n, args.iters, args.steps)
        seed(n)
        xe, xd = timed(run_unrolled, n, args.iters, args.steps)
        seed(n)
        fe, fd = timed(run_fused, n, args.iters, args.steps)
        print('%10d | %9.3f %9.3f    | %9.3f %9.3f    | %5.2fx | %8.3f | %5.2fx'
              % (n, ue, ud, fe, fd, (ue + ud) / max(fe + fd, 1e-9),
                 xe + xd, (ue + ud) / max(xe + xd, 1e-9)))

    if _PROF:
        # Sub-launch counts: how many CUDA kernels each form really
        # issues, so the per-call vs per-launch split is measured
        # rather than inferred from the two timings.
        for label, fn in (('unfused', run_unfused), ('fused', run_fused)):
            seed(args.sizes[0])
            ti.sync()
            ti.profiler.clear_kernel_profiler_info()
            fn(args.sizes[0], args.iters)
            ti.sync()
            print()
            print('%s: ONE step of %d iterations, n = %d'
                  % (label, args.iters, args.sizes[0]))
            ti.profiler.print_kernel_profiler_info('count')

    print('\nenqueue >> drain means the GPU is starved and the cost is '
          'dispatch.\nIf fusing pays most at small n and least at large n, '
          'dispatch is the bound.')


if __name__ == '__main__':
    main()
