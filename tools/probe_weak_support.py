"""Which cut vertices drift out of the surface, and why?

The jagged collar edges are not created at the moment of the cut: the cut
surface is clean and then slowly deforms, with individual tets sliding out of
place. A picked offender (bunny, tet #135591) looked like this:

    tet #135591  W=0  W_rest=0  INERT(permanent) [SLIVER]
      vert  3466 [ORIG ]  mass 2.2904e-01  vel (+0.0348, +0.0060, +0.0006)
      vert 19365 [ORIG ]  mass 2.6219e-02  vel (+0.0364, +0.0109, +0.0006)
      vert 34437 [ORIG ]  mass 1.5987e-01  vel (+0.0354, +0.0103, +0.0002)
      vert 44080 [INTER]  mass 1.3181e-02  vel (+0.0524, +0.0131, +0.0212)

Two facts in that dump, both structural rather than numerical:

  1. The drawn face belongs to an INERT element. Sliver culling sets W=0, so
     the element contributes no force (_get_force skips W<=0) and no stiffness
     (_tet_jacobian multiplies by W=0). Nothing resists shearing that face;
     its shape is whatever its vertices' OTHER live tets leave it.

  2. The cut-made vertex is an order of magnitude lighter than the ORIG
     vertices it shares the face with, and it is the only one of the four with
     a velocity off the common drift (z = +0.0212 against +0.0006). Mass comes
     from live tets only, so a vertex holding one small live element is light,
     and f = ma gives it that much more acceleration under the same load.

Vertices held ONLY by slivers are meant to be caught by the orphan test in
_build_sliver_and_orphan_data and kinematically slaved to a master. But that
test is `vol_by_vert < median_live_volume * 1e-4`, which one small live element
clears by orders of magnitude. So there is a band between "slaved" and
"properly supported" that nothing handles.

This measures whether that band is where the artifacts live. Per sample frame,
for every vertex, DRIFT is how far it has moved relative to its own live-tet
neighbours since the cut:

    drift(v) = || (x_v - x_v^cut) - mean_{u in live_nbrs(v)} (x_u - x_u^cut) ||

Rigid motion, gravity sag and the opening separation all cancel in that
difference, so what is left is exactly "this vertex moved out of place
relative to the mesh around it", which is what the eye is reporting.

Reported: the worst drifters with their support numbers, and mean drift
bucketed by acceleration ratio, which is the thing to look at. If drift rises
monotonically with the ratio, weak support is the mechanism. If it does not,
it is not, and the ratio is a red herring.

    python tools/probe_weak_support.py --mesh _bunny_jacobson
    python tools/probe_weak_support.py --mesh liver-smooth --no-corotational-tangent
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
    """Matches bench_fem_pipeline/_random_cut_plane so cuts are comparable."""
    theta = rng.uniform(0.0, 2.0 * np.pi)
    phi = np.arccos(rng.uniform(-1.0, 1.0))
    n = np.array([np.sin(phi) * np.cos(theta),
                  np.sin(phi) * np.sin(theta), np.cos(phi)])
    n /= np.linalg.norm(n)
    a = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    b = np.cross(n, a)
    b /= np.linalg.norm(b)
    return n, np.zeros(3), b


class Support:
    """Per-vertex support and relative drift, straight out of the fields."""

    def __init__(self, sim, method):
        self.sim = sim
        self.method = method
        self.pos0 = None

    def _live(self):
        sim = self.sim
        nt, nv = sim.n_tets, sim.n_verts
        tets = sim._tets.to_numpy()[:nt]
        W = sim._W.to_numpy()[:nt].astype(np.float64)
        ok = (tets >= 0).all(axis=1) & (tets < nv).all(axis=1)
        return tets, W, (W > 0.0) & ok, ok, nv

    def snapshot_rest(self):
        """Reference positions, capacity-sized and filled in as verts appear.

        The first blade advance swaps the mesh into the full-split superset,
        which is larger than the mesh at setup_cut (41,691 -> 45,919 verts on
        the bunny), so a fixed snapshot taken at the cut cannot cover it. Each
        vertex is instead captured the first time it exists, which is the right
        reference anyway: a cut-made vertex should be measured from where the
        cut put it, not from a position it never had.
        """
        cap = self.sim.positions.to_numpy().shape[0]
        self.pos0 = np.full((cap, 3), np.nan, dtype=np.float64)

    def capture(self):
        """Cheap per-frame pass so a vertex's reference is its birth position.

        Called every frame, unlike the full scan: the superset appears at the
        first blade advance, and waiting for the next sample frame would charge
        50 frames of motion to the reference.
        """
        if self.pos0 is None:
            return
        nv = self.sim.n_verts
        if nv > len(self.pos0):
            return
        pos = self.sim.positions.to_numpy()[:nv].astype(np.float64)
        fresh = np.isnan(self.pos0[:nv, 0])
        if fresh.any():
            self.pos0[:nv][fresh] = pos[fresh]

    def __call__(self):
        tets, W, live, ok, nv = self._live()
        pos = self.sim.positions.to_numpy()[:nv].astype(np.float64)
        if self.pos0 is None or len(self.pos0) < nv:
            return None
        fresh = np.isnan(self.pos0[:nv, 0])
        if fresh.any():
            self.pos0[:nv][fresh] = pos[fresh]

        n_live = np.zeros(nv, dtype=np.int64)
        n_inert = np.zeros(nv, dtype=np.int64)
        np.add.at(n_live, tets[live].ravel(), 1)
        np.add.at(n_inert, tets[ok & ~live].ravel(), 1)

        vol = np.zeros(nv, dtype=np.float64)
        np.add.at(vol, tets[live].ravel(), np.repeat(W[live], 4) / 4.0)
        floor = float(np.median(W[live])) * 1e-4 if live.any() else 0.0

        mass = self.sim._masses.to_numpy()[:nv].astype(np.float64)

        # Neighbour sums over the live-tet graph, and the neighbour mass MIN of
        # each vertex's live neighbourhood. Median would hide the one heavy
        # ORIG partner that makes the ratio bite; min is the conservative read.
        t = tets[live]
        d = pos - self.pos0[:nv]
        nsum = np.zeros((nv, 3), dtype=np.float64)
        ncnt = np.zeros(nv, dtype=np.int64)
        nbmass = np.full(nv, np.inf, dtype=np.float64)
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                np.add.at(nsum, t[:, i], d[t[:, j]])
                np.add.at(ncnt, t[:, i], 1)
                np.minimum.at(nbmass, t[:, i], mass[t[:, j]])
        has_nb = ncnt > 0
        drift = np.zeros(nv, dtype=np.float64)
        drift[has_nb] = np.linalg.norm(
            d[has_nb] - nsum[has_nb] / ncnt[has_nb, None], axis=1)

        # Local length scale: mean length of the vertex's own live-tet edges in
        # the reference configuration. Absolute drift is biased by element
        # size, and the cut's worst offenders turned out to sit in tets ~1000x
        # the median volume, so an unnormalised comparison between ORIG and
        # cut-made vertices mostly measures how big their elements are.
        # drift / L is scale free and is the number that decides whether
        # cut-made vertices genuinely move out of place.
        lsum = np.zeros(nv, dtype=np.float64)
        lcnt = np.zeros(nv, dtype=np.int64)
        p0 = self.pos0[:nv]
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                el = np.linalg.norm(p0[t[:, i]] - p0[t[:, j]], axis=1)
                np.add.at(lsum, t[:, i], el)
                np.add.at(lcnt, t[:, i], 1)
        scale = np.where(lcnt > 0, lsum / np.maximum(lcnt, 1), np.nan)
        rel = np.where((lcnt > 0) & (scale > 0.0), drift / scale, 0.0)

        # How much harder equal force accelerates this vertex than the
        # lightest-supported member of its own live neighbourhood.
        ratio = np.where(mass > 0.0, nbmass / np.maximum(mass, 1e-30), np.inf)
        ratio[~np.isfinite(ratio)] = 0.0

        orph = np.zeros(nv, dtype=bool)
        oids = getattr(self.method, '_orphan_ids', None)
        if oids is not None and len(oids) > 0:
            o = np.asarray(oids, dtype=np.int64)
            orph[o[o < nv]] = True

        return dict(n_live=n_live, n_inert=n_inert, vol=vol, floor=floor,
                    mass=mass, drift=drift, ratio=ratio, orphan=orph,
                    has_nb=has_nb, nv=nv, rel=rel, scale=scale)


def _cls(v, n_orig, n_split):
    if n_orig is None:
        return 'ORIG'
    if v < n_orig:
        return 'ORIG'
    if n_split is None or v < n_split:
        return 'INTER'
    return 'DUP'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', default='_bunny_jacobson', choices=list(MESH_CONFIG))
    ap.add_argument('--seed', type=int, default=5)
    ap.add_argument('--volumetric', action='store_true', default=True)
    ap.add_argument('--no-volumetric', dest='volumetric', action='store_false')
    ap.add_argument('--corotational-tangent', dest='corot',
                    action='store_true', default=True)
    ap.add_argument('--no-corotational-tangent', dest='corot',
                    action='store_false')
    ap.add_argument('--tangent-trace', action='store_true', default=False,
                    help='sniffed from argv by the simulator at import time')
    ap.add_argument('--every', type=int, default=50)
    ap.add_argument('--settle', type=int, default=300)
    ap.add_argument('--max-frames', type=int, default=1500)
    ap.add_argument('--top', type=int, default=15)
    args = ap.parse_args()

    params = dict(SIM_PARAMS)
    params['volumetric'] = args.volumetric
    params['corotational_tangent'] = args.corot

    print('mesh %s  volumetric=%s  corotational_tangent=%s'
          % (args.mesh, args.volumetric, args.corot), flush=True)

    tet_mesh = build_tetrahedral(f'{args.mesh}_tet',
                                 models_path() / f'{args.mesh}.obj',
                                 target_faces=MESH_CONFIG[args.mesh],
                                 tet_scale=1.0)
    method = FEMMethod(cg_iters=25, sliver_vol_threshold=1e-5,
                       progressive_cut=True)
    method.initialize(tet_mesh, params)
    dt = method.time_step
    sim = method._simulator
    sup = Support(sim, method)
    print('  %d verts / %d tets' % (sim.n_verts, sim.n_tets), flush=True)

    for _ in range(30):
        method.step(dt)

    rng = np.random.default_rng(args.seed)
    normal, origin, blade_dir = random_cut_plane(rng)
    if not method.setup_cut(normal, origin, blade_dir):
        print('  cut plane missed the mesh; try another --seed')
        return
    n_orig = method.n_orig
    n_split = getattr(method, '_n_split', None)
    print('  cut set up: %d verts / %d tets, n_orig=%s n_split=%s'
          % (sim.n_verts, sim.n_tets, n_orig, n_split), flush=True)

    # Drift is measured from the cut, so everything before it is subtracted out.
    sup.snapshot_rest()

    d0 = sup()
    if d0 is not None:
        n_oz = int(((d0['n_live'] == 0) & d0['has_nb']).sum())
        print('  at cut: %d orphans, %d verts with zero live tets, '
              'orphan floor %.4g' % (int(d0['orphan'].sum()), n_oz,
                                     d0['floor']), flush=True)

    travel = method.initial_blade_travel
    if travel == 0.0 and getattr(method, '_progressive_cut', False):
        sched, cross = method._split_schedule, method._crossing_mask
        if sched is not None and cross is not None and cross.any():
            travel = float(sched[cross].min()) - 1e-3

    print('\ndrift = movement relative to own live-tet neighbours since the '
          'cut; rel = that over the local rest edge length (scale free)')
    print('%6s %7s | %9s %9s %6s | %9s %9s | %9s'
          % ('frame', 'phase', 'rel ORIG', 'rel CUT', 'x', 'max rel',
             'at vert', 'max abs'), flush=True)

    last = None
    frames, done = 0, False
    while frames < args.max_frames:
        if not done:
            travel += method.blade_speed * dt
            done = method.advance_blade(travel)
        method.step(dt)
        frames += 1
        sup.capture()
        if done:
            args.max_frames = min(args.max_frames, frames + args.settle)
        if frames % args.every:
            continue
        d = sup()
        if d is None:
            continue
        last = d
        m = d['has_nb']
        _no = int(getattr(method, '_full_n_orig', n_orig) or n_orig)
        isnew = np.arange(d['nv']) >= _no
        o_sel, c_sel = m & ~isnew, m & isnew
        rel = np.where(m, d['rel'], 0.0)
        k = int(np.argmax(rel))
        r_o = d['rel'][o_sel].mean() if o_sel.any() else np.nan
        r_c = d['rel'][c_sel].mean() if c_sel.any() else np.nan
        print('%6d %7s | %9.4g %9.4g %6.1f | %9.4g %9d | %9.4g'
              % (frames, 'cut' if not done else 'settle', r_o, r_c,
                 (r_c / r_o) if r_o else np.nan, rel[k], k,
                 d['drift'][m].max()), flush=True)

    if last is None:
        print('no samples')
        return

    # Index spaces only become meaningful after the superset is built: at
    # setup_cut a progressive cut has not inserted anything yet, so n_orig ==
    # n_split there and every cut-made vertex would mislabel as DUP.
    n_orig = int(getattr(method, '_full_n_orig', n_orig) or n_orig)
    n_split = getattr(method, '_full_n_split', n_split)
    n_split = int(n_split) if n_split is not None else None
    print('\nindex spaces: ORIG < %s <= INTER < %s <= DUP' % (n_orig, n_split))

    d = last
    m = d['has_nb']
    order = np.argsort(-np.where(m, d['rel'], -1.0))[:args.top]
    print('\nWORST %d drifters at the final sample, by RELATIVE drift:'
          % args.top)
    print('%8s %6s %8s %10s %9s %10s %6s %6s %7s'
          % ('vert', 'class', 'rel', 'drift', 'edge len', 'mass', 'live',
             'inert', 'accel'))
    for v in order:
        v = int(v)
        print('%8d %6s %8.3f %10.4g %9.4g %10.4g %6d %6d %7.1f%s'
              % (v, _cls(v, n_orig, n_split), d['rel'][v], d['drift'][v],
                 d['scale'][v], d['mass'][v], d['n_live'][v],
                 d['n_inert'][v], d['ratio'][v],
                 '  ORPHAN' if d['orphan'][v] else ''))

    r, dr = d['ratio'][m], d['drift'][m]
    print('\nPopulation (%d verts with live neighbours):' % int(m.sum()))
    for lo, hi, lbl in ((0.0, 2.0, 'ratio < 2'), (2.0, 5.0, '2 <= ratio < 5'),
                        (5.0, 20.0, '5 <= ratio < 20'),
                        (20.0, np.inf, 'ratio >= 20')):
        sel = (r >= lo) & (r < hi)
        if not sel.any():
            print('  %-16s n=0' % lbl)
            continue
        print('  %-16s n=%-7d mean drift %.4g   p95 %.4g   max %.4g'
              % (lbl, int(sel.sum()), dr[sel].mean(),
                 np.percentile(dr[sel], 95), dr[sel].max()))
    band = m & (d['vol'] < d['floor'] * 1e3) & ~d['orphan']
    print('  verts under 1000x the orphan floor and NOT slaved: %d'
          % int(band.sum()))
    if band.any():
        print('    their mean drift %.4g against %.4g for everyone else'
              % (d['drift'][band].mean(), d['drift'][m & ~band].mean()))
    cc = np.corrcoef(np.log10(np.maximum(r, 1e-6)),
                     np.log10(np.maximum(dr, 1e-12)))[0, 1]
    print('  log-log correlation between accel ratio and drift: %+.3f' % cc)

    # ---- Is the REST shape itself wrong on cut-made elements? -------------
    # The worst drifters came out heavy, not light: masses of 24 to 122 where
    # the median vertex sits far lower. Mass is W * density / 4 summed over
    # live tets, and W is the rest volume that _init_tet_data computes from
    # whatever positions were uploaded. So an inflated mass means an inflated
    # REST volume, which means the element is measuring strain against a rest
    # shape it never had, and will hold its vertices at the wrong place. These
    # distributions say whether that is confined to cut-made elements.
    idx = np.arange(d['nv'])
    cls_of = np.where(idx < n_orig, 0,
                      np.where((n_split is None) | (idx < (n_split or 0)), 1, 2))
    print('\nvertex mass by class (live-tet volume * density):')
    for k, lbl in ((0, 'ORIG'), (1, 'INTER'), (2, 'DUP')):
        sel = m & (cls_of == k)
        if not sel.any():
            print('  %-5s n=0' % lbl)
            continue
        q = np.percentile(d['mass'][sel], [50, 95, 100])
        print('  %-5s n=%-7d median %.4g   p95 %.4g   max %.4g'
              % (lbl, int(sel.sum()), q[0], q[1], q[2]))
        print('        drift: abs mean %.4g   rel mean %.4g   rel p99 %.4g   '
              'rel max %.4g'
              % (d['drift'][sel].mean(), d['rel'][sel].mean(),
                 np.percentile(d['rel'][sel], 99), d['rel'][sel].max()))

    nt, nv = sim.n_tets, sim.n_verts
    tets = sim._tets.to_numpy()[:nt]
    W = sim._W.to_numpy()[:nt].astype(np.float64)
    ok = (tets >= 0).all(axis=1) & (tets < nv).all(axis=1)
    livet = (W > 0.0) & ok
    newt = (tets >= n_orig).any(axis=1) & livet
    oldt = (~(tets >= n_orig).any(axis=1)) & livet
    print('live tet rest volume W:')
    for sel, lbl in ((oldt, 'all-ORIG'), (newt, 'has cut-made vert')):
        if not sel.any():
            print('  %-18s n=0' % lbl)
            continue
        q = np.percentile(W[sel], [50, 99, 100])
        print('  %-18s n=%-7d median %.4g   p99 %.4g   max %.4g'
              % (lbl, int(sel.sum()), q[0], q[1], q[2]))
    print('  live tets with W above 100x the all-ORIG median: %d (%d of them '
          'hold a cut-made vert)'
          % (int((livet & (W > 100.0 * np.median(W[oldt]))).sum()),
             int((newt & (W > 100.0 * np.median(W[oldt]))).sum())))

    # ---- Is the slaving itself the thing putting verts out of place? ------
    # _apply_orphan_kinematics_kernel runs every step and sets
    #   positions[orphan] = positions[master] + offset
    # with offset frozen at the cut. So a slaved vertex does not deform with
    # its surroundings, it rides one master rigidly. Any relative drift it
    # shows is the slaving's own error, by construction, not a force.
    typ = float(np.nanmedian(d['scale'][m]))
    print('\nslaving (position = master + offset frozen at the cut); typical '
          'rest edge length %.4g:' % typ)
    for sel, lbl in ((d['orphan'] & m, 'slaved'), (~d['orphan'] & m, 'free')):
        if not sel.any():
            print('  %-7s n=0' % lbl)
            continue
        print('  %-7s n=%-6d rel: mean %.3f p99 %.3f max %.3f | abs: mean '
              '%.4g max %.4g | %d past one typical edge (%.0f%%)'
              % (lbl, int(sel.sum()), d['rel'][sel].mean(),
                 np.percentile(d['rel'][sel], 99), d['rel'][sel].max(),
                 d['drift'][sel].mean(), d['drift'][sel].max(),
                 int((d['drift'][sel] > typ).sum()),
                 100.0 * float((d['drift'][sel] > typ).mean())))

    print('\nrest volumes of the worst drifters\' own live tets:')
    for v in order[:5]:
        v = int(v)
        rows = np.where((tets == v).any(axis=1) & livet)[0]
        if len(rows) == 0:
            continue
        print('  vert %-7d %-6s W: min %.4g  median %.4g  max %.4g  (n=%d)'
              % (v, ('ORIG', 'INTER', 'DUP')[cls_of[v]], W[rows].min(),
                 np.median(W[rows]), W[rows].max(), len(rows)))


if __name__ == '__main__':
    main()
