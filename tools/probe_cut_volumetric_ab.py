"""What does the volumetric term actually move during a cut?

probe_cut_volumetric.py compared two separate runs and found their summary
statistics identical to four digits: same min det(F), same worst element, same
tr(S). That rules out the first hypothesis (an unbounded volumetric force on a
cut-made sliver driving the mesh) because such a force would have changed the
trajectory, and it also showed the bad sliver and the ~2,000 inverted elements
are there with the term OFF, so they are not the artifact either.

So compare the two configurations DIRECTLY: build both simulators in one
process, give them the same cut, step them in lockstep, and report where their
positions diverge. That answers "which vertices does the volumetric term
move", which is the question the eye is answering when it sees a jagged collar.

Reported per sample frame: the largest position difference and the vertex it
belongs to, how many vertices differ measurably, and whether the divergence
sits on cut-made vertices (index >= n_orig) or on original ones.

    python tools/probe_cut_volumetric_ab.py --mesh liver-smooth
"""
import argparse

import numpy as np

from tetcut.assets import models_path
from tetcut.meshing.build import build_tetrahedral
from tetcut.methods.simulation_method import FEMMethod

MESH_CONFIG = {
    'sphere': None, 'liver-smooth': 3500, 'dragon_clean': 1500,
    '_bunny_jacobson': 15000, '_bunny_jacobson_full': None,
    'Armadillo_simplified': None, 'Armadillo_verysimplified': None,
}

SIM_PARAMS = {
    'density': 1000.0, 'young_modulus': 3.5714e4, 'poisson_ratio': 0.3,
    'damping': 0.995, 'gravity': [0.0, -9.81, 0.0], 'v_max': 20.0,
    'time_step': 0.01, 'stiffness': 2000.0, 'opening_speed': 2.0,
    'opening_ramp_frames': 30, 'blade_speed': 0.35,
}


def random_cut_plane(rng):
    theta = rng.uniform(0.0, 2.0 * np.pi)
    phi = np.arccos(rng.uniform(-1.0, 1.0))
    n = np.array([np.sin(phi) * np.cos(theta),
                  np.sin(phi) * np.sin(theta), np.cos(phi)])
    n /= np.linalg.norm(n)
    a = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    b = np.cross(n, a)
    b /= np.linalg.norm(b)
    return n, np.zeros(3), b


def build(tet_mesh, volumetric):
    params = dict(SIM_PARAMS)
    params['volumetric'] = volumetric
    m = FEMMethod(cg_iters=25, sliver_vol_threshold=1e-5, progressive_cut=True)
    m.initialize(tet_mesh, params)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', default='liver-smooth', choices=list(MESH_CONFIG))
    ap.add_argument('--seed', type=int, default=5)
    ap.add_argument('--every', type=int, default=25)
    ap.add_argument('--max-frames', type=int, default=1000)
    ap.add_argument('--tol', type=float, default=1e-4,
                    help='position difference counted as a real divergence')
    args = ap.parse_args()

    tet_mesh = build_tetrahedral(f'{args.mesh}_tet',
                                 models_path() / f'{args.mesh}.obj',
                                 target_faces=MESH_CONFIG[args.mesh],
                                 tet_scale=1.0)

    print('building both simulators on the same mesh ...', flush=True)
    A = build(tet_mesh, True)      # volumetric ON
    B = build(tet_mesh, False)     # volumetric OFF
    dt = A.time_step

    for _ in range(30):
        A.step(dt)
        B.step(dt)

    rng = np.random.default_rng(args.seed)
    normal, origin, blade_dir = random_cut_plane(rng)
    okA = A.setup_cut(normal, origin, blade_dir)
    okB = B.setup_cut(normal, origin, blade_dir)
    if not (okA and okB):
        print('cut plane missed the mesh; try another --seed')
        return
    n_orig = A.n_orig
    print('cut set up on both: %d verts, n_orig = %s'
          % (A.vertex_count, n_orig), flush=True)
    if A.vertex_count != B.vertex_count:
        print('WARNING: the two cuts produced different vertex counts '
              '(%d vs %d); the comparison below is void'
              % (A.vertex_count, B.vertex_count))
        return

    travel = A.initial_blade_travel
    if travel == 0.0 and getattr(A, '_progressive_cut', False):
        sched, cross = A._split_schedule, A._crossing_mask
        if sched is not None and cross is not None and cross.any():
            travel = float(sched[cross].min()) - 1e-3

    print('\n%6s %6s | %11s %7s | %9s %7s %7s | %s'
          % ('frame', 'phase', 'max |dpos|', 'vert', 'n>tol', 'on cut',
             'on orig', 'max |dvel|'), flush=True)

    frames, doneA, doneB = 0, False, False
    worst = None
    while frames < args.max_frames:
        if not doneA:
            travel += A.blade_speed * dt
            doneA = A.advance_blade(travel)
            doneB = B.advance_blade(travel)
        A.step(dt)
        B.step(dt)
        frames += 1
        if frames % args.every:
            continue
        pa, pb = A.get_positions(), B.get_positions()
        va, vb = A.get_velocities(), B.get_velocities()
        n = min(len(pa), len(pb))
        d = np.linalg.norm(pa[:n] - pb[:n], axis=1)
        dv = np.linalg.norm(va[:n] - vb[:n], axis=1)
        k = int(np.argmax(d))
        big = np.nonzero(d > args.tol)[0]
        on_cut = int((big >= n_orig).sum()) if n_orig else 0
        on_orig = int(big.size - on_cut)
        if worst is None or d[k] > worst[1]:
            worst = (frames, float(d[k]), k, big.size, on_cut, on_orig)
        print('%6d %6s | %11.4g %7d | %9d %7d %7d | %.4g'
              % (frames, 'cut' if not doneA else 'settle', d[k], k,
                 big.size, on_cut, on_orig, dv.max()), flush=True)

    print('\nWORST divergence: frame %d, |dpos| = %.4g at vertex %d'
          % (worst[0], worst[1], worst[2]))
    print('  %d vertices past tol=%g: %d cut-made, %d original'
          % (worst[3], args.tol, worst[4], worst[5]))
    print('  n_orig = %s, so vertices >= n_orig were created by the cut'
          % n_orig)


if __name__ == '__main__':
    main()
