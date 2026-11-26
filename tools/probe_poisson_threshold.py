"""Where does the volumetric oscillation actually begin, and what does it look
like in numbers rather than on screen?

Everything known about this so far comes from one person pushing a mesh with a
mouse and reporting what they saw. That established the symptom, which was the
right first step, but it leaves two things unmeasured: the ratio at which it
starts (0.3 is clean and 0.4 is not, and nothing between has been tried), and
whether a candidate fix helped, since "it looks better" does not survive being
compared against a run from yesterday.

This reproduces the interactive load headless, on the SAME mesh, with the SAME
pull, and reduces a run to three numbers. That makes the threshold a
measurement and makes any fix a before-and-after.

The load is a copy of the force-mode drag in pick_inspector.py, down to the
critically damped constant c = 2 sqrt(k): grab the vertices within a radius of
a surface point, pull them toward a goal displaced INTO the body, cap the
spring at a_max, leave the vertices free so the material can resist. Pinned
drag modes cannot show this at all, because a pinned vertex is written to the
cursor and the material has no say.

Metrics, per configuration:

  min det(F)    smallest deformation gradient determinant over the run.
                Negative means elements inverted.
  inverted      how many were inverted at the worst frame.
  alternation   THE oscillation metric. Fraction of frames, over the grabbed
                region, where a vertex's velocity along the push axis has the
                opposite sign to the frame before. A settling body moves one
                way and stops, giving a number near zero. A body whose
                implicit step overshoots and is thrown back every frame gives
                a number near one. This is the period-2 signature seen by
                pausing and single-stepping, turned into a scalar.

                It must be read alongside min det(F), because it can be
                fooled by a WORSE failure: the unprojected corotational
                tangent reports a lower alternation than the default one at
                nu = 0.45 while inverting a quarter of the mesh to
                det(F) = -5.6e6. A mesh flying apart is not oscillating. Low
                alternation only means stability when the determinants are
                also sane.

A note on cost. Each Poisson ratio needs its own simulator, because mu and
lambda are baked into the compiled kernel as constants, so the sweep pays one
kernel compile per ratio regardless of mesh size. Expect a few minutes of
compiling before the first row.

Run:  python tools/probe_poisson_threshold.py
      python tools/probe_poisson_threshold.py --nu 0.4 --frames 400
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tests'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import femkit as fk  # noqa: E402

from tetcut.meshing import build_tetrahedral  # noqa: E402

E_MOD = 3.5714e4
DENSITY = 1000.0
DT, DAMPING, VMAX, CG_ITERS = 0.01, 1.0, 10.0, 20
K_ACCEL, A_MAX = 200.0, 500.0

NUS = (0.0, 0.2, 0.3, 0.35, 0.375, 0.4, 0.425, 0.45)


def bunny():
    # target_faces must match MESH_CONFIG in examples/fem_cut.py, or this is
    # not the mesh the symptom was reported on. Without it the build gives
    # 214,783 tets against the 170,424 of an interactive run.
    from tetcut.assets import models_path
    return build_tetrahedral('_bunny_jacobson_tet',
                             models_path() / '_bunny_jacobson.obj',
                             target_faces=15000)


def grab_region(verts, n_want=23):
    """The vertices a mouse grab would control: a small patch on the surface.

    Chosen deterministically as the n_want nearest neighbours of the vertex
    furthest along +x, so every configuration in the sweep pulls on exactly
    the same material.
    """
    seed = int(np.argmax(verts[:, 0]))
    d = np.linalg.norm(verts - verts[seed], axis=1)
    return np.argsort(d)[:n_want], seed


def det_stats(sim, n_t):
    """min det(F) and inverted count, from the current configuration."""
    pos = sim.positions.to_numpy()
    tets = sim._tets.to_numpy()[:n_t]
    B = sim._B.to_numpy()[:n_t]
    W = sim._W.to_numpy()[:n_t]
    live = W > 0.0
    p = pos[tets[live]]
    Ds = np.stack([p[:, 0] - p[:, 3], p[:, 1] - p[:, 3], p[:, 2] - p[:, 3]],
                  axis=2)
    F = Ds @ B[live]
    d = np.linalg.det(F)
    return float(d.min()), int((d < 0).sum())


def run(nu, frames, push, quiet=False):
    mesh = run.mesh
    verts = mesh.vertices.astype(np.float32)
    tets = mesh.tetrahedra

    y = verts[:, 1]
    fixed = (y < y.min() + (y.max() - y.min()) * 0.05).astype(np.int32)

    sim = fk.make_sim(verts, tets, young_modulus=E_MOD, poisson_ratio=nu,
                      density=DENSITY, fixed=fixed, volumetric=True,
                      corotational_tangent=run.corot,
                      tangent_psd=run.psd,
                      adaptive_substeps=run.substeps,
                      osc_threshold=run.osc_threshold)
    n_v, n_t = len(verts), len(tets)

    grabbed, seed = grab_region(verts)
    axis = push / np.linalg.norm(push)
    goal = verts[grabbed] + push          # target displaced INTO the body

    worst_det, worst_inv = np.inf, 0
    flips = 0
    samples = 0
    capped_frames = 0
    prev_sign = None
    c = 2.0 * np.sqrt(K_ACCEL)

    for f in range(frames):
        pos = sim.positions.to_numpy()[grabbed]
        vel = sim.velocities.to_numpy()
        spring = K_ACCEL * (goal - pos)
        mag = np.linalg.norm(spring, axis=1)
        over = mag > A_MAX
        if over.any():
            spring[over] *= (A_MAX / mag[over])[:, None]
            capped_frames += 1
        vel[grabbed] += (spring - c * vel[grabbed]) * DT
        sim.velocities.from_numpy(vel)

        sim.step(DT, DAMPING, VMAX, CG_ITERS)

        # Measure only after the pull has had time to load the material;
        # the first frames are a transient and would count as oscillation.
        if f > frames // 4:
            v_axis = sim.velocities.to_numpy()[grabbed] @ axis
            sign = np.sign(v_axis)
            if prev_sign is not None:
                flips += int(((sign * prev_sign) < 0).sum())
                samples += len(grabbed)
            prev_sign = sign
            d_min, n_inv = det_stats(sim, n_t)
            if d_min < worst_det:
                worst_det = d_min
            worst_inv = max(worst_inv, n_inv)

    return (worst_det, worst_inv, (flips / samples if samples else 0.0),
            capped_frames / frames, sim.substep_frames / frames,
            sim.substep_total / frames, sim.substep_failures)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench-json', dest='bench_json', default=None,
                    metavar='PATH', help="Write this sweep's rows to PATH as JSON, with the commit and configuration that produced them, instead of leaving them in the terminal.")
    ap.add_argument('--nu', type=float, default=None,
                    help='single ratio instead of the sweep')
    ap.add_argument('--nus', type=str, default=None,
                    help='comma-separated ratios instead of the full sweep, '
                         'e.g. 0.4,0.425,0.45 -- each one costs a kernel '
                         'compile, so narrowing matters')
    ap.add_argument('--frames', type=int, default=300)
    ap.add_argument('--adaptive-substeps', dest='substeps', type=int,
                    default=0, metavar='N',
                    help='retry a frame in up to N substeps when an element '
                         'lands near inversion (0 = off). Run the sweep with '
                         'and without, same seed mesh, same pull: that is the '
                         'before-and-after.')
    ap.add_argument('--osc-threshold', dest='osc_threshold', type=float,
                    default=0.2)
    ap.add_argument('--corotational-tangent', dest='corot',
                    action='store_true', default=False,
                    help='differentiate the rotation in the implicit '
                         'Jacobian. Run the sweep with and without, same '
                         'seed mesh, same pull: that is the before-and-after '
                         'for the tangent fix.')
    ap.add_argument('--no-tangent-psd', dest='psd', action='store_false',
                    default=True,
                    help='skip the positive semi-definite projection of that '
                         'tangent. Expected to be WORSE than either other '
                         'configuration, because CG truncates on the first '
                         'iteration and returns its initial guess.')
    ap.add_argument('--push', type=float, default=8.0,
                    help='how far INTO the body the goal sits, in -x units. '
                         'Must be large enough to SATURATE the a_max cap, or '
                         'the probe measures a gentle poke and reports that '
                         'nothing is wrong. The interactive run that showed '
                         'the symptom had a cursor lag of 10.6 and capped on '
                         '84 per cent of frames; 0.6 capped on none of them.')
    args = ap.parse_args()

    print('building the bunny ...', flush=True)
    run.mesh = bunny()
    run.substeps = args.substeps
    run.osc_threshold = args.osc_threshold
    run.corot = args.corot
    run.psd = args.psd
    print('  %d verts / %d tets\n'
          % (len(run.mesh.vertices), len(run.mesh.tetrahedra)), flush=True)

    push = np.array([-args.push, 0.0, 0.0], dtype=np.float32)
    if args.nu is not None:
        nus = (args.nu,)
    elif args.nus:
        nus = tuple(float(x) for x in args.nus.split(','))
    else:
        nus = NUS

    print('volumetric ON, E = %.4g, dt = %g, cg_iters = %d, %d frames'
          % (E_MOD, DT, CG_ITERS, args.frames))
    print('adaptive substeps: %s'
          % ('%dx above osc = %g'
             % (args.substeps, args.osc_threshold) if args.substeps else 'OFF'))
    print('tangent: %s'
          % ('corotational, PSD projection %s'
             % ('ON' if args.psd else 'OFF') if args.corot
             else 'default (rotation held at the rest shape)'))
    print('force-mode pull, k = %g capped at %g, goal %g into the body\n'
          % (K_ACCEL, A_MAX, args.push), flush=True)
    print('%8s %10s %12s %10s %13s %8s %9s %8s'
          % ('nu', 'lambda/mu', 'min det(F)', 'inverted', 'alternation',
             'capped', 'substepd', 'extra/fr'))
    print('-' * 90)
    _rows = []
    for nu in nus:
        ratio = 2.0 * nu / (1.0 - 2.0 * nu) if nu < 0.5 else float('inf')
        d, inv, alt, cap, sub, extra, fails = run(nu, args.frames, push)
        _rows.append({'nu': nu, 'lambda_over_mu': ratio, 'min_det_F': d,
                      'inverted': int(inv), 'reversing_frac': alt,
                      'capped_frac': cap, 'substepped_frac': sub,
                      'extra_substeps_per_frame': extra,
                      'unrecovered': int(fails)})
        flag = ''
        # Order matters: a blown-up mesh reports LOW alternation, so the
        # determinant has to be checked before the oscillation metric is
        # allowed to say anything reassuring.
        if d < -100.0:
            flag = '  <-- DIVERGED, alternation is meaningless here'
        elif inv > 0:
            flag = '  <-- inverts'
        elif alt > 0.25:
            flag = '  <-- oscillates'
        if fails:
            flag += ' (%d unrecovered)' % fails
        print('%8.3f %10.2f %12.4f %10d %12.1f%% %7.0f%% %8.0f%% %8.2f%s'
              % (nu, ratio, d, inv, 100.0 * alt, 100.0 * cap,
                 100.0 * sub, extra, flag), flush=True)

    from tetcut import bench_utils as _bench
    _bench.record_table(
        'poisson_threshold',
        ['nu', 'lambda_over_mu', 'min_det_F', 'inverted', 'reversing_frac',
         'capped_frac', 'substepped_frac', 'extra_substeps_per_frame',
         'unrecovered'],
        _rows,
        thesis_table='tab:nusweep',
        frames=int(args.frames), push=float(push),
        corotational_tangent=bool(args.corot), tangent_psd=bool(args.psd),
        k_accel=K_ACCEL, a_max=A_MAX,
        metric=('fraction of per-vertex velocity samples in the grabbed '
                'region that reverse sign along the push axis between '
                'consecutive steps'))
    if _bench.json_path():
        _bench.flush()

    print('\nalternation is the fraction of frames a grabbed vertex reverses')
    print('direction along the push axis. Near zero is a body that settles;')
    print('near one is the period-2 overshoot seen by single-stepping.')
    print('Read it with min det(F): a mesh that has flown apart reports a LOW')
    print('alternation, so the metric only means stability when det(F) is sane.')


if __name__ == '__main__':
    main()
