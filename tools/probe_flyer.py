"""Catch the vertex that flies off the collar, in the act.

probe_weak_support.py found, and then ruled out, two tempting explanations for
the jagged collar: weak support (mass ratio to neighbours correlates with drift
at -0.010, i.e. not at all) and orphan slaving (slaved verts have the LOWEST
absolute drift of any group, 0.017 mean against 0.048 for free verts). What it
did find, and what this follows up, is a transient:

    frame   phase |  rel ORIG   rel CUT      x |   max rel   at vert |   max abs
    1000     cut |    0.4356    0.8489    1.9 |     5.021      5053 |     1.508
    1100     cut |    0.4526     1.005    2.2 |     122.4     43698 |     72.52
    1200     cut |    0.4934     1.013    2.1 |     72.41     43698 |     42.89
    1300     cut |    0.4791    0.9203    1.9 |      44.4     43698 |      26.3
    1400     cut |     0.458    0.9257    2.0 |     50.18     45334 |     12.87
    1500     cut |      0.43     0.821    1.9 |     14.03     36589 |     1.052

A cut-made vertex goes ~800 typical edge lengths out of place and comes back
over ~400 frames. At v_max = 20 and dt = 0.01 that is 0.2 per frame, so the
excursion is a sustained clamp-speed flight, not a single bad step. The mesh
then recovers, which is why the collar is reported as "fine and then slowly
changes" rather than broken on arrival.

This watches every frame for a vertex above a velocity threshold and dumps what
is driving it: mass, live/inert tet counts, the rest volume of its live tets
(a near-degenerate live element is a force generator), the nodal force, whether
it is clamped at v_max, and whether it is slaved. Reads _forces after the step,
so the force shown is the one the last step actually used.

    python tools/probe_flyer.py --mesh _bunny_jacobson
    python tools/probe_flyer.py --mesh _bunny_jacobson --thresh 2 --watch 43698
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
    ap.add_argument('--thresh', type=float, default=2.0,
                    help='|v| above which a vertex is reported (v_max is 20)')
    ap.add_argument('--watch', type=int, default=None,
                    help='also report this vertex every --log-every frames')
    ap.add_argument('--log-every', type=int, default=25,
                    help='frames between repeat reports of the same vertex')
    ap.add_argument('--max-frames', type=int, default=2000)
    ap.add_argument('--settle', type=int, default=200)
    ap.add_argument('--cut-gate', dest='cut_gate', action='store_true',
                    default=False,
                    help='Hold a cut-made vert until its LAST sub-tet is born '
                         'instead of releasing it at the first. Off by '
                         'default, matching the app; this flag is the A/B for '
                         'the birth-stretch split below.')
    args = ap.parse_args()

    params = dict(SIM_PARAMS)
    params['volumetric'] = args.volumetric
    params['corotational_tangent'] = args.corot
    params['cut_vertex_gate'] = args.cut_gate

    print('mesh %s  volumetric=%s  corotational_tangent=%s  cut_gate=%s  thresh=%.3g'
          % (args.mesh, args.volumetric, args.corot, args.cut_gate, args.thresh),
          flush=True)

    tet_mesh = build_tetrahedral(f'{args.mesh}_tet',
                                 models_path() / f'{args.mesh}.obj',
                                 target_faces=MESH_CONFIG[args.mesh],
                                 tet_scale=1.0)
    method = FEMMethod(cg_iters=25, sliver_vol_threshold=1e-5,
                       progressive_cut=True)
    method.initialize(tet_mesh, params)
    dt = method.time_step
    sim = method._simulator
    v_max = float(SIM_PARAMS['v_max'])

    for _ in range(30):
        method.step(dt)
    rng = np.random.default_rng(args.seed)
    normal, origin, blade_dir = random_cut_plane(rng)
    if not method.setup_cut(normal, origin, blade_dir):
        print('  cut plane missed the mesh; try another --seed')
        return

    travel = method.initial_blade_travel
    if travel == 0.0 and getattr(method, '_progressive_cut', False):
        sched, cross = method._split_schedule, method._crossing_mask
        if sched is not None and cross is not None and cross.any():
            travel = float(sched[cross].min()) - 1e-3

    tets_cache = [None]      # filled after the superset exists

    def tet_stats(v):
        """Rest volumes of v's live tets, and its live/inert counts."""
        nt, nv = sim.n_tets, sim.n_verts
        if tets_cache[0] is None or len(tets_cache[0]) != nt:
            tets_cache[0] = sim._tets.to_numpy()[:nt]
        tets = tets_cache[0]
        W = sim._W.to_numpy()[:nt].astype(np.float64)
        rows = np.where((tets == v).any(axis=1))[0]
        if len(rows) == 0:
            return 0, 0, np.nan, np.nan
        live = rows[W[rows] > 0.0]
        wmin = W[live].min() if len(live) else np.nan
        wmed = float(np.median(W[live])) if len(live) else np.nan
        return len(live), len(rows) - len(live), wmin, wmed

    # ---- Strain at birth --------------------------------------------------
    # A split sub-tet's rest shape B is computed once, in _init_superset_layout,
    # from the positions the mesh had at cut setup. Its vertices are written
    # much later, when the blade reaches its parent, interpolated from the
    # CURRENT (deformed) endpoint positions. So the element's first F is
    # current_shape @ rest_inverse_from_setup, and if those disagree the
    # element is born strained and fires a restoring impulse on frame one of
    # its life. That is what the decaying 1e4-6e5 forces look like. This
    # measures it: every frame, diff the live mask and compute F for the tets
    # that just came alive.
    #
    # Distinguishes the two candidate causes, which want opposite fixes:
    #   born strained  -> recompute B at activation (rest = birth shape)
    #   bad shape only -> cull on shape quality instead of volume
    live_prev = [None]

    def birth_strain(prev_active):
        nt = sim.n_tets
        W = sim._W.to_numpy()[:nt]
        live = W > 0.0
        prev = live_prev[0]
        if prev is None or len(prev) != nt:
            live_prev[0] = live.copy()
            return None
        fresh = live & ~prev
        live_prev[0] = live.copy()
        n = int(fresh.sum())
        if n == 0:
            return None
        rows = np.where(fresh)[0]
        if tets_cache[0] is None or len(tets_cache[0]) != nt:
            tets_cache[0] = sim._tets.to_numpy()[:nt]
        t = tets_cache[0][rows]
        B = sim._B.to_numpy()[rows]
        pos = sim.positions.to_numpy()[:sim.n_verts]
        p3 = pos[t[:, 3]]
        Ds = np.stack([pos[t[:, i]] - p3 for i in range(3)], axis=2)
        F = Ds @ B
        s = np.linalg.svd(F, compute_uv=False)
        det = np.linalg.det(F)

        # Why would F differ from the PARENT's F at all? A linear tet deforms
        # affinely, the sub-tet's rest shape is the lerp of the parent's rest
        # vertices at parameter t, and its birth position is the lerp of the
        # parent's current vertices at the same t. Those correspond exactly
        # under an affine map, so F_child should equal F_parent and the child
        # should inherit the parent's strain with no impulse.
        #
        # The correspondence breaks if a cut-made vertex is no longer AT its
        # interpolation. An INTER vertex lies on an edge shared by several
        # parent tets with different schedule times; it is written once, when
        # the first of them activates, and is excluded from newly_active_v
        # afterwards. So a later sibling is born around a vertex that has been
        # moving freely under FEM for hundreds of frames.
        #
        # resid measures exactly that: distance from each cut-made vertex to
        # lerp(pos[vi], pos[vj], t), over the element's own edge length. drifted
        # counts the element's cut-made verts that were already live before
        # this frame. If the big stretches sit on the drifted ones, that is the
        # mechanism, and the fix is about when vertices are positioned, not
        # about which rest configuration B is built from.
        resid = np.full(len(rows), np.nan)
        n_drift = np.zeros(len(rows), dtype=np.int64)
        vi_f = getattr(method, '_inter_vi_full', None)
        vj_f = getattr(method, '_inter_vj_full', None)
        t_f = getattr(method, '_inter_t_full', None)
        no = int(getattr(method, '_full_n_orig', 0) or 0)
        # _active_verts_used is the authoritative record of which verts have
        # already been written and unpinned. Inferring it from "had a live tet
        # last frame" undercounts: a vert is marked active, written and unpinned
        # when ANY sibling slot activates, sliver slots included, and
        # _zero_W_rest_kernel deactivates those at once -- so such a vert has
        # been drifting freely while owning no live tet.
        live_vert_prev = np.zeros(sim.n_verts, dtype=bool)
        if prev_active is not None:
            n_c = min(len(prev_active), sim.n_verts)
            live_vert_prev[:n_c] = prev_active[:n_c]
        else:
            pv = np.where(prev)[0]
            if len(pv):
                vp = tets_cache[0][pv].ravel()
                live_vert_prev[vp[vp < sim.n_verts]] = True
        if vi_f is not None and no > 0:
            edge = np.linalg.norm(Ds, axis=1).mean(axis=1)
            for col in range(4):
                v = t[:, col]
                isnew = v >= no
                if not isnew.any():
                    continue
                vv = v[isnew]
                pred = (pos[vi_f[vv]] * (1.0 - t_f[vv][:, None])
                        + pos[vj_f[vv]] * t_f[vv][:, None])
                r = np.linalg.norm(pos[vv] - pred, axis=1) / np.maximum(
                    edge[isnew], 1e-30)
                cur = resid[isnew]
                resid[isnew] = np.where(np.isnan(cur), r, np.maximum(cur, r))
                n_drift[isnew] += live_vert_prev[vv].astype(np.int64)
        # Peak singular value is the stretch ratio against the stored rest
        # shape: 1.0 is unstrained, 2.0 is twice as long, 100 is nonsense.
        # The child's own parent, measured at the same instant. A linear tet
        # deforms affinely, so a correctly born child should show exactly its
        # parent's stretch: inherited strain, not an impulse. The parent's
        # unsplit slot has just been deactivated but its B survives, so its F
        # is still computable from the current pristine positions.
        pstretch = np.full(len(rows), np.nan)
        fap = getattr(method, '_full_all_tets_parent', None)
        pus = getattr(method, '_parent_unsplit_slot', None)
        sref = getattr(method, '_super_tets_ref', None)
        cmask = getattr(method, '_crossing_mask', None)
        if fap is not None and pus is not None and sref is not None:
            nft = len(method._full_all_tets)
            cidx = np.where(cmask)[0] if cmask is not None else None
            par = np.full(len(rows), -1, dtype=np.int64)
            lo = rows < nft
            par[lo] = np.asarray(fap, dtype=np.int64)[rows[lo]]
            if cidx is not None:
                hi = (~lo) & ((rows - nft) < len(cidx))
                par[hi] = cidx[rows[hi] - nft]
            uslot = np.full(len(rows), -1, dtype=np.int64)
            good = par >= 0
            uslot[good] = np.asarray(pus, dtype=np.int64)[par[good]]
            good &= uslot >= 0
            if good.any():
                us = uslot[good]
                tv = np.asarray(sref, dtype=np.int64)[us]
                okv = (tv >= 0).all(axis=1) & (tv < sim.n_verts).all(axis=1)
                if okv.any():
                    us2 = us[okv]
                    tv2 = tv[okv]
                    Bp = sim._B.to_numpy()[us2]
                    q3 = pos[tv2[:, 3]]
                    Dp = np.stack([pos[tv2[:, i]] - q3 for i in range(3)],
                                  axis=2)
                    sp_ = np.linalg.svd(Dp @ Bp, compute_uv=False)
                    idxg = np.where(good)[0][okv]
                    pstretch[idxg] = sp_[:, 0]

        fresh_v = (n_drift == 0)
        return dict(n=n, smax=float(s[:, 0].max()),
                    sv=s[:, 0].copy(), resid=resid.copy(),
                    n_drift=n_drift.copy(), pstretch=pstretch.copy(),
                    smax_fresh=(float(s[fresh_v, 0].max())
                                if fresh_v.any() else np.nan),
                    smax_drift=(float(s[~fresh_v, 0].max())
                                if (~fresh_v).any() else np.nan),
                    n_fresh=int(fresh_v.sum()), n_dr=int((~fresh_v).sum()),
                    smax_med=float(np.median(s[:, 0])),
                    smin=float(s[:, 2].min()), detmin=float(det.min()),
                    n_inverted=int((det <= 0.0).sum()),
                    n_over2=int((s[:, 0] > 2.0).sum()),
                    n_over10=int((s[:, 0] > 10.0).sum()),
                    worst=int(rows[int(np.argmax(s[:, 0]))]),
                    worst_W=float(W[rows[int(np.argmax(s[:, 0]))]]))

    births = []
    orph = set()
    print('\n%6s %7s | %8s %6s %8s %9s %10s | %6s %6s %10s %10s'
          % ('frame', 'phase', 'vert', 'class', '|v|', 'mass', '|f|',
             'live', 'inert', 'min W', 'median W'), flush=True)

    n_orig = None
    last_log = {}
    flyers = {}
    frames, done = 0, False
    while frames < args.max_frames:
        # Snapshot before the blade advances: this is the set of verts already
        # written and unpinned by an EARLIER frame, which is what "had time to
        # drift" means.
        _av = getattr(method, '_active_verts_used', None)
        prev_active = None if _av is None else np.asarray(_av).copy()
        if not done:
            travel += method.blade_speed * dt
            done = method.advance_blade(travel)
        method.step(dt)
        frames += 1
        if done:
            args.max_frames = min(args.max_frames, frames + args.settle)

        bs = birth_strain(prev_active)
        if bs is not None:
            births.append(bs)
            if bs['n_over2'] or bs['detmin'] <= 0.0:
                print('%6d %7s | BIRTH: %d tets activated, stretch max %.4g '
                      '(median %.4g), %d past 2x, %d past 10x, min sv %.3g, '
                      'min det %.4g, %d inverted; worst slot %d (W %.4g)'
                      % (frames, 'cut' if not done else 'settle', bs['n'],
                         bs['smax'], bs['smax_med'], bs['n_over2'],
                         bs['n_over10'], bs['smin'], bs['detmin'],
                         bs['n_inverted'], bs['worst'], bs['worst_W']),
                      flush=True)

        nv = sim.n_verts
        vel = sim.velocities.to_numpy()[:nv]
        sp = np.linalg.norm(vel, axis=1)
        k = int(np.argmax(sp))

        # Aggregate line: how much of the mesh is pinned at the v_max clamp,
        # and the worst acceleration anywhere. The clamp firing is the real
        # signature of a runaway -- ordinary separation runs at 6-12 units/s,
        # so a speed threshold alone just logs normal motion. |f|/m is what
        # distinguishes "moving fast because the cut is opening" from "being
        # thrown".
        n_clamped = int((sp >= v_max - 1e-3).sum())
        if frames % 100 == 0:
            fo = sim._forces.to_numpy()[:nv]
            ms = sim._masses.to_numpy()[:nv].astype(np.float64)
            acc = np.linalg.norm(fo, axis=1) / np.maximum(ms, 1e-12)
            j = int(np.argmax(acc))
            print('%6d %7s | mesh: %d verts at v_max, max |f|/m = %.4g at '
                  'vert %d (mass %.3g, |f| %.4g), median |v| %.3g'
                  % (frames, 'cut' if not done else 'settle', n_clamped,
                     acc[j], j, ms[j], np.linalg.norm(fo[j]),
                     float(np.median(sp))), flush=True)

        cand = [k] if sp[k] > args.thresh else []
        if args.watch is not None and args.watch < nv:
            cand.append(int(args.watch))

        for v in cand:
            if frames - last_log.get(v, -10 ** 9) < args.log_every:
                continue
            last_log[v] = frames
            if n_orig is None:
                n_orig = int(getattr(method, '_full_n_orig', 0) or 0)
                n_split = getattr(method, '_full_n_split', None)
                n_split = int(n_split) if n_split else n_orig
                oid = getattr(method, '_orphan_ids', None)
                if oid is not None and len(oid) > 0:
                    orph.update(int(x) for x in np.asarray(oid))
            cls = ('ORIG' if v < n_orig
                   else ('INTER' if v < n_split else 'DUP'))
            mass = float(sim._masses.to_numpy()[v])
            f = float(np.linalg.norm(sim._forces.to_numpy()[v]))
            nl, ni, wmin, wmed = tet_stats(v)
            flyers.setdefault(v, []).append((frames, float(sp[v])))
            print('%6d %7s | %8d %6s %8.3f %9.3g %10.4g | %6d %6d %10.4g '
                  '%10.4g%s%s'
                  % (frames, 'cut' if not done else 'settle', v, cls, sp[v],
                     mass, f, nl, ni, wmin, wmed,
                     '  AT_VMAX' if sp[v] >= v_max - 1e-3 else '',
                     '  ORPHAN' if v in orph else ''), flush=True)

    if births:
        tot = sum(b['n'] for b in births)
        o2 = sum(b['n_over2'] for b in births)
        o10 = sum(b['n_over10'] for b in births)
        inv = sum(b['n_inverted'] for b in births)
        print('\nSTRAIN AT BIRTH over %d activation events, %d tets:'
              % (len(births), tot))
        print('  stretch past 2x: %d (%.2f%%)   past 10x: %d (%.3f%%)   '
              'born inverted: %d (%.3f%%)'
              % (o2, 100.0 * o2 / tot, o10, 100.0 * o10 / tot,
                 inv, 100.0 * inv / tot))
        print('  worst stretch %.4g, median of per-event medians %.4g'
              % (max(b['smax'] for b in births),
                 float(np.median([b['smax_med'] for b in births]))))

        sv = np.concatenate([b['sv'] for b in births])
        rs = np.concatenate([b['resid'] for b in births])
        nd = np.concatenate([b['n_drift'] for b in births])
        print('\n  split by whether the element was born around a cut-made '
              'vertex that was ALREADY live (and so had drifted off its '
              'interpolation):')
        for sel, lbl in ((nd == 0, 'all verts written at birth'),
                         (nd > 0, 'has a pre-existing live cut vert')):
            if not sel.any():
                print('    %-34s n=0' % lbl)
                continue
            q = np.percentile(sv[sel], [50, 95, 100])
            print('    %-34s n=%-6d stretch median %.4g  p95 %.4g  max %.4g'
                  % (lbl, int(sel.sum()), q[0], q[1], q[2]))
        for k in (1, 2, 3):
            sel = nd == k
            if sel.any():
                print('      exactly %d drifted: n=%-5d stretch median %.4g  '
                      'max %.4g' % (k, int(sel.sum()),
                                    float(np.median(sv[sel])),
                                    float(sv[sel].max())))
        ps = np.concatenate([b['pstretch'] for b in births])
        okp = np.isfinite(ps) & np.isfinite(sv)
        print('\n  child birth stretch vs its PARENT\'s stretch at the same '
              'instant (affine theory says these are equal):')
        for sel, lbl in ((okp & (nd == 0), 'all verts written at birth'),
                         (okp & (nd > 0), 'has a pre-existing live cut vert')):
            if not sel.any():
                print('    %-34s n=0' % lbl)
                continue
            ratio = sv[sel] / np.maximum(ps[sel], 1e-30)
            q = np.percentile(ratio, [50, 95, 100])
            print('    %-34s n=%-6d parent stretch median %.4g | '
                  'child/parent median %.4g  p95 %.4g  max %.4g'
                  % (lbl, int(sel.sum()), float(np.median(ps[sel])),
                     q[0], q[1], q[2]))
        if (okp & (nd == 0)).any():
            sel = okp & (nd == 0)
            agree = float((np.abs(sv[sel] / np.maximum(ps[sel], 1e-30) - 1.0)
                           < 0.05).mean())
            print('    of the clean group, %.1f%% match their parent within '
                  '5%% (pure inherited strain, no impulse)' % (100.0 * agree))

        okr = np.isfinite(rs) & np.isfinite(sv)
        if okr.sum() > 2:
            print('  residual |pos - lerp(endpoints)| over element edge '
                  'length: median %.4g  p95 %.4g  max %.4g'
                  % (float(np.median(rs[okr])),
                     float(np.percentile(rs[okr], 95)), float(rs[okr].max())))
            cc = np.corrcoef(np.log10(np.maximum(rs[okr], 1e-12)),
                             np.log10(np.maximum(sv[okr], 1e-12)))[0, 1]
            print('  log-log correlation between that residual and birth '
                  'stretch: %+.3f' % cc)

    print('\n%d distinct vertices went past |v| = %.3g' % (len(flyers),
                                                           args.thresh))
    for v, hist in sorted(flyers.items(),
                          key=lambda kv: -max(s for _, s in kv[1]))[:12]:
        fr = [f for f, _ in hist]
        print('  vert %-7d first frame %-6d last %-6d peak |v| %.3f'
              % (v, min(fr), max(fr), max(s for _, s in hist)))


if __name__ == '__main__':
    main()
