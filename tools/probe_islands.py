"""How many freely rotating islands does sliver culling leave behind?

Sliver culling decides per element, on volume. It can leave a connected group
of live elements attached to the rest of the mesh through one vertex, which
corotational FEM lets spin about that vertex at zero energy cost (three exact
rotational zero modes), or through one edge (one zero mode). Nothing restores
them; only damping removes the motion. A measured instance on the bunny, the
cluster around INTER 44080, has its three softest stiffnesses at 1.00e-04,
2.07e-04 and 3.98e-04 against a stiffest of 1.51e+04, with the softest mode
100 per cent a rigid rotation about the single attaching vertex 34437.

The detector lives in tetcut.cutting.connectivity so the eventual fix can call
the same code. This drives it over a real progressive cut and answers the two
questions that decide what the fix should be:

  * HOW MANY are there, and how big. A handful of two-element islands in the
    collar is a different problem from hundreds.
  * CAN THEY BE RECONNECTED. For each island, is there a culled element that
    would attach it, and does that element have enough rest volume to carry
    any stiffness? `_init_tet_data` zeroes B when W <= 1e-11, so a candidate
    below that reconnects the topology and nothing else. Where a usable
    candidate exists, the fix is to keep it back (crude cell agglomeration).
    Where none does, the fallback is to deactivate the whole group so its
    vertices become true orphans -- safe in the sense fork commit 6f0f368
    cared about, because no live element survives to have an unbalanced force.

    python tools/probe_islands.py --mesh _bunny_jacobson
    python tools/probe_islands.py --mesh _bunny_jacobson --during 3
"""
import argparse

import numpy as np

from tetcut.assets import models_path
from tetcut.cutting.connectivity import find_underattached_components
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
    'cut_vertex_gate': False,
    # OFF here by default: this tool measures what culling leaves behind, so
    # it must see the unrepaired state. Pass --reconnect to verify the fix,
    # which should report zero components.
    'island_reconnect': False,
}

# _init_tet_data zeroes B below this, so a kept element under it would be live
# and still contribute no stiffness.
W_USABLE = 1e-11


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


def analyse(method, label):
    """Run the detector on the CURRENT live set and report."""
    sim = method._simulator
    nt, nv = sim.n_tets, sim.n_verts
    tets = sim._tets.to_numpy()[:nt].astype(np.int64)
    W = sim._W.to_numpy()[:nt].astype(np.float64)
    ok = (tets >= 0).all(axis=1) & (tets < nv).all(axis=1)
    live = (W > 0.0) & ok

    print(f"\n===== {label} =====", flush=True)
    isl = find_underattached_components(tets, live, nv)
    if not isl:
        print("[Islands] none: every live component is attached through at "
              "least three vertices", flush=True)
        return isl

    pt = [c for c in isl if c['zero_modes'] == 3]
    ed = [c for c in isl if c['zero_modes'] == 1]
    sizes = np.array([len(c['slots']) for c in isl])
    print(f"[Islands] {len(isl)} under-attached components: "
          f"{len(pt)} point-attached (3 zero modes each), "
          f"{len(ed)} edge-attached (1 each)", flush=True)
    print(f"[Islands] sizes in elements: min {sizes.min()} "
          f"median {int(np.median(sizes))} max {sizes.max()}, "
          f"{int(sizes.sum())} elements and "
          f"{len(np.unique(np.concatenate([c['verts'] for c in isl])))} verts "
          f"in total", flush=True)
    print(f"[Islands] that is {3 * len(pt) + len(ed)} spurious zero modes in "
          f"the system", flush=True)

    # Can each one be reconnected by putting back a culled element?
    #
    # Candidate volumes CANNOT come from _W_rest: _zero_W_rest_kernel sets it
    # to zero on exactly the culled slivers, which are the elements of
    # interest. Recompute the rest volume from the setup-time positions, which
    # is also the quantity the sliver decision itself was made on.
    dead = np.where(ok & ~live)[0]
    try:
        P = np.asarray(method._full_final_pos, dtype=np.float64)
        ST = np.asarray(method._super_tets_ref, dtype=np.int64)
        D = P[ST[:, :3]] - P[ST[:, 3]][:, None, :]
        rest_vol = np.abs(np.linalg.det(D)) / 6.0
    except Exception as e:
        print(f"[Islands] (rest volumes unavailable: {e})", flush=True)
        rest_vol = np.zeros(nt)
    med_live = float(np.median(W[live])) if live.any() else float('nan')

    # Narrow `dead` once to rows touching ANY island vertex; without this the
    # per-island scan is O(islands x all dead rows).
    all_iv = np.unique(np.concatenate([c['verts'] for c in isl]))
    dead = dead[np.isin(tets[dead], all_iv).any(axis=1)]
    drows = tets[dead]
    dvol = rest_vol[dead] if len(rest_vol) == nt else np.zeros(len(dead))

    usable, unusable, none_at_all = 0, 0, 0
    best_of = {}
    for i, c in enumerate(isl):
        # A candidate must touch the island AND something outside it that is
        # not already an attachment vertex, so reinstating it genuinely adds
        # attachment rather than re-joining the island to itself.
        in_g = np.isin(drows, c['verts'])
        out_g = ~in_g & ~np.isin(drows, c['attach'])
        m = in_g.any(axis=1) & out_g.any(axis=1)
        if not m.any():
            none_at_all += 1
            best_of[i] = (None, 0.0)
            continue
        k = int(np.argmax(np.where(m, dvol, -1.0)))
        bw = float(dvol[k])
        best_of[i] = (int(dead[k]), bw)
        if bw > W_USABLE:
            usable += 1
        else:
            unusable += 1
    print(f"[Islands] reconnectable by keeping back one culled element: "
          f"{usable} with a candidate that carries stiffness "
          f"(rest volume > {W_USABLE:g}), {unusable} candidate exists but is "
          f"below that and would reconnect the topology only, "
          f"{none_at_all} no candidate at all", flush=True)
    if usable:
        bv = np.array([w for (_, w) in best_of.values() if w > W_USABLE])
        print(f"[Islands] those candidates' rest volumes: median {np.median(bv):.3e}"
              f"  min {bv.min():.3e}  max {bv.max():.3e}   "
              f"(median LIVE element volume {med_live:.3e}, so the worst one "
              f"kept would be {med_live / max(bv.min(), 1e-300):.0f}x below "
              f"typical)", flush=True)

    for i, c in enumerate(isl[:8]):
        att = ', '.join(str(int(x)) for x in c['attach'])
        vs = ', '.join(str(int(x)) for x in c['verts'][:8])
        wsum = float(W[c['slots']].sum())
        be, bw = best_of.get(i, (None, 0.0))
        cand = ('no candidate' if be is None
                else f"best candidate slot {be} rest vol {bw:.3e}")
        print(f"[Islands]   {len(c['slots'])} elem, "
              f"{c['zero_modes']} zero modes, W sum {wsum:.3e}, "
              f"attached at [{att}] -- {cand}", flush=True)
        print(f"[Islands]      verts: {vs}"
              f"{' ...' if len(c['verts']) > 8 else ''}", flush=True)
    if len(isl) > 8:
        print(f"[Islands]   ... and {len(isl) - 8} more", flush=True)
    return isl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mesh', default='_bunny_jacobson', choices=list(MESH_CONFIG))
    ap.add_argument('--seed', type=int, default=5)
    ap.add_argument('--during', type=int, default=0,
                    help='Also analyse this many times DURING the cut, evenly '
                         'spaced. Progressive activation can leave a group '
                         'transiently dangling even when the end state is '
                         'sound, and that transient is long enough to see.')
    ap.add_argument('--max-frames', type=int, default=2000)
    ap.add_argument('--reconnect', action='store_true', default=False,
                    help='Enable the fix (keep back load-bearing culled '
                         'elements) and re-measure. Expect zero components.')
    args = ap.parse_args()

    params = dict(SIM_PARAMS)
    params['island_reconnect'] = args.reconnect
    print(f"mesh {args.mesh}  seed {args.seed}  "
          f"island_reconnect={args.reconnect}", flush=True)

    tet_mesh = build_tetrahedral(f'{args.mesh}_tet',
                                 models_path() / f'{args.mesh}.obj',
                                 target_faces=MESH_CONFIG[args.mesh],
                                 tet_scale=1.0)
    method = FEMMethod(cg_iters=25, sliver_vol_threshold=1e-5,
                       progressive_cut=True)
    method.initialize(tet_mesh, params)
    dt = method.time_step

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

    # Sample by FRACTION OF CROSSING PARENTS SPLIT, not by blade travel. The
    # schedule is not uniform in travel -- on the bunny, 99.8 per cent of the
    # elements that will ever activate have done so by a quarter of the travel
    # range -- so spacing the checks over travel measures the end state
    # several times and never the cut.
    n_cross = int(np.count_nonzero(method._crossing_mask))
    checks = (list(np.linspace(0.0, 1.0, args.during + 2)[1:-1])
              if args.during > 0 else [])

    frames, done, nchk = 0, False, 0
    while frames < args.max_frames:
        if not done:
            travel += method.blade_speed * dt
            done = method.advance_blade(travel)
        method.step(dt)
        frames += 1
        sm = getattr(method, '_split_mask', None)
        prog = (float(np.count_nonzero(sm)) / n_cross
                if sm is not None and n_cross else 0.0)
        while nchk < len(checks) and prog >= checks[nchk]:
            tgt = checks[nchk]
            nchk += 1
            analyse(method, f"DURING the cut, frame {frames}, "
                            f"{100.0 * prog:.0f}% of crossing parents split "
                            f"(target {100.0 * tgt:.0f}%)")
        if done:
            break

    print(f"\ncut finished at frame {frames}", flush=True)
    for _ in range(100):
        method.step(dt)
    analyse(method, f"END STATE, frame {frames + 100}")


if __name__ == '__main__':
    main()
