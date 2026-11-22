"""Why does the volumetric term wreck a cut collar?

`--no-volumetric` removes the jagged collar edges and the triangles that pop
off after a cut, so the volumetric stress is implicated. The question this
answers is WHICH elements it acts on, because two mechanisms predict the same
symptom and want opposite fixes:

  FORCE SPIKE on degenerate elements. The volumetric stress is
  lambda*(tr(S) - 3)*R with no bound on tr(S), and a cut manufactures slivers
  by splitting tets against a plane. On a sliver that the separation
  stretches, the term is large and unbounded. Fix: bound it (Irving's
  singular-value clamp, or a per-element ramp that takes lambda to zero on a
  bad element).

  LOCKING of the collar. A linear tetrahedron cannot deform at constant
  volume, so a thin collar held by explicit cutting springs goes rigid and
  the springs win. Fix: a mixed element, or retuned spring stiffness. No
  force spike would appear.

So: run the same cut with the term on and off, and report per frame the worst
det(F), the inverted count, and the largest nodal force the VOLUMETRIC part
alone contributes -- attributed to the element that produced it, with that
element's volume, shape quality, and whether the cut created it.

Diagnostics are numpy over the simulator's own fields, so the solver is
untouched.

    python tools/probe_cut_volumetric.py --mesh liver-smooth
    python tools/probe_cut_volumetric.py --mesh _bunny_jacobson --no-volumetric
"""
import argparse
import time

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
    """Matches bench_fem_pipeline/_random_cut_plane so the cut is comparable."""
    theta = rng.uniform(0.0, 2.0 * np.pi)
    phi = np.arccos(rng.uniform(-1.0, 1.0))
    n = np.array([np.sin(phi) * np.cos(theta),
                  np.sin(phi) * np.sin(theta), np.cos(phi)])
    n /= np.linalg.norm(n)
    a = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    b = np.cross(n, a)
    b /= np.linalg.norm(b)
    return n, np.zeros(3), b


class Scan:
    """Per-element deformation diagnostics, straight out of the fields."""

    def __init__(self, sim):
        self.sim = sim

    def __call__(self, la_eff):
        sim = self.sim
        nt = sim._n_tets
        tets = sim._tets.to_numpy()[:nt]
        B = sim._B.to_numpy()[:nt]
        W = sim._W.to_numpy()[:nt]
        pos = sim.positions.to_numpy()[:sim._n_verts]

        live = W > 0.0
        idx = np.nonzero(live)[0]
        if idx.size == 0:
            return None
        t, b, w = tets[idx], B[idx], W[idx]
        p3 = pos[t[:, 3]]
        Ds = np.stack([pos[t[:, i]] - p3 for i in range(3)], axis=2)
        F = Ds @ b
        det = np.linalg.det(F)

        # tr(S) = sum of singular values with det(F)'s sign folded into the
        # smallest, which is the convention ti.svd and ti.polar_decompose use.
        U, s, Vt = np.linalg.svd(F)
        s = s.copy()
        flip = np.linalg.det(U) * np.linalg.det(Vt) < 0.0
        s[flip, 2] *= -1.0
        trS = s.sum(axis=1)

        # The volumetric nodal force alone: H = -W * lambda*(trS-3) * R @ B^T,
        # whose columns are the forces on nodes 0..2 (node 3 takes the sum).
        R = U @ Vt
        R[flip] = (U * np.array([1.0, 1.0, -1.0])) [flip] @ Vt[flip]
        coef = -w * la_eff * (trS - 3.0)
        H = coef[:, None, None] * (R @ np.transpose(b, (0, 2, 1)))
        fmag = np.linalg.norm(H, axis=1).max(axis=1)

        # Shape quality: signed volume over the cube of the RMS edge length.
        # Scale free, and far sharper than volume alone at finding slivers.
        e = [pos[t[:, i]] - pos[t[:, j]]
             for i in range(4) for j in range(i + 1, 4)]
        rms = np.sqrt(np.mean([np.sum(x * x, axis=1) for x in e], axis=0))
        qual = w / np.maximum(rms ** 3, 1e-30)

        k = int(np.argmax(fmag))
        return {
            'min_det': float(det.min()),
            'inverted': int((det <= 0.0).sum()),
            'max_trS_dev': float(np.abs(trS - 3.0).max()),
            'max_fvol': float(fmag[k]),
            'worst_elem': int(idx[k]),
            'worst_W': float(w[k]),
            'worst_qual': float(qual[k]),
            'worst_trS': float(trS[k]),
            'median_qual': float(np.median(qual)),
            'n_live': int(idx.size),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', default='liver-smooth', choices=list(MESH_CONFIG))
    ap.add_argument('--seed', type=int, default=5)
    ap.add_argument('--volumetric', action='store_true', default=True)
    ap.add_argument('--no-volumetric', dest='volumetric', action='store_false')
    ap.add_argument('--corotational-tangent', dest='corot',
                    action='store_true', default=True)
    ap.add_argument('--no-corotational-tangent', dest='corot',
                    action='store_false')
    ap.add_argument('--no-tangent-psd', dest='tangent_psd',
                    action='store_false', default=True)
    ap.add_argument('--tangent-trace', action='store_true', default=False,
                    help='the simulator sniffs this from argv at '
                         'import time; declared so argparse takes it')
    ap.add_argument('--every', type=int, default=25,
                    help='scan every N frames (the scan is the slow part)')
    ap.add_argument('--max-frames', type=int, default=1200)
    ap.add_argument('--settle', type=int, default=200,
                    help='frames to keep stepping after the blade finishes')
    args = ap.parse_args()

    params = dict(SIM_PARAMS)
    params['volumetric'] = args.volumetric
    params['corotational_tangent'] = args.corot
    params['tangent_psd'] = args.tangent_psd

    print('mesh %s, volumetric=%s, corotational=%s, psd=%s, scan every %d'
          % (args.mesh, args.volumetric, args.corot, args.tangent_psd,
             args.every), flush=True)

    tet_mesh = build_tetrahedral(f'{args.mesh}_tet',
                                 models_path() / f'{args.mesh}.obj',
                                 target_faces=MESH_CONFIG[args.mesh],
                                 tet_scale=1.0)
    method = FEMMethod(cg_iters=25, sliver_vol_threshold=1e-5,
                       progressive_cut=True)
    method.initialize(tet_mesh, params)
    dt = method.time_step
    sim = method._simulator
    scan = Scan(sim)
    la_eff = float(getattr(sim, '_la_eff', 0.0)) or 1.0   # 1.0 to still see shape
    n_tets_pre = sim._n_tets
    print('  %d verts / %d tets, la_eff = %.4g'
          % (sim._n_verts, n_tets_pre, getattr(sim, '_la_eff', 0.0)), flush=True)

    for _ in range(30):
        method.step(dt)
    print('  settled. baseline: %s' % _fmt(scan(la_eff), n_tets_pre), flush=True)

    rng = np.random.default_rng(args.seed)
    normal, origin, blade_dir = random_cut_plane(rng)
    t0 = time.perf_counter()
    if not method.setup_cut(normal, origin, blade_dir):
        print('  cut plane missed the mesh; try another --seed')
        return
    print('  setup_cut %.2f s, tets %d -> %d'
          % (time.perf_counter() - t0, n_tets_pre, sim._n_tets), flush=True)

    travel = method.initial_blade_travel
    if travel == 0.0 and getattr(method, '_progressive_cut', False):
        sched, cross = method._split_schedule, method._crossing_mask
        if sched is not None and cross is not None and cross.any():
            travel = float(sched[cross].min()) - 1e-3

    print('\n%6s %5s | %10s %8s %9s | %10s %7s %9s %9s %6s'
          % ('frame', 'phase', 'min det', 'inverted', 'max|trS-3|',
             'max f_vol', 'elem', 'its vol', 'its qual', 'new?'), flush=True)
    worst = None
    frames, done = 0, False
    while frames < args.max_frames:
        if not done:
            travel += method.blade_speed * dt
            done = method.advance_blade(travel)
        method.step(dt)
        frames += 1
        if done and frames > args.max_frames:
            break
        if frames % args.every == 0 or (done and frames % 5 == 0):
            d = scan(la_eff)
            if d is None:
                continue
            if worst is None or d['max_fvol'] > worst['max_fvol']:
                worst = dict(d, frame=frames)
            print('%6d %5s | %10.4g %8d %9.3g | %10.4g %7d %9.3g %9.3g %6s'
                  % (frames, 'cut' if not done else 'settle',
                     d['min_det'], d['inverted'], d['max_trS_dev'],
                     d['max_fvol'], d['worst_elem'], d['worst_W'],
                     d['worst_qual'],
                     'YES' if d['worst_elem'] >= n_tets_pre else 'no'),
                  flush=True)
        if done:
            args.max_frames = min(args.max_frames, frames + args.settle)

    print('\nWORST volumetric force over the run:')
    if worst is not None:
        print('  frame %d, element %d, |f_vol| = %.4g'
              % (worst['frame'], worst['worst_elem'], worst['max_fvol']))
        print('  that element: volume %.4g, quality %.4g (median %.4g), '
              'tr(S) %.4g' % (worst['worst_W'], worst['worst_qual'],
                              worst['median_qual'], worst['worst_trS']))
        print('  created by the cut: %s'
              % ('YES' % () if worst['worst_elem'] >= n_tets_pre else 'no'))
        print('  min det(F) %.4g, inverted %d of %d live'
              % (worst['min_det'], worst['inverted'], worst['n_live']))


def _fmt(d, n_pre):
    if d is None:
        return 'no live elements'
    return ('min det %.4g, inverted %d, max|trS-3| %.3g, max f_vol %.4g, '
            'median qual %.4g' % (d['min_det'], d['inverted'],
                                  d['max_trS_dev'], d['max_fvol'],
                                  d['median_qual']))


if __name__ == '__main__':
    main()
