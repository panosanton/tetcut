"""
Scaling sweep -- how the FEM pipeline scales with vertex and tetrahedron count.

Runs bench_fem_pipeline.py once per mesh configuration, each in its OWN
process, and collates the results into one table (printed + CSV + JSON). A
fresh process per mesh matters: Taichi initialises globally and fields are
capacity-allocated, so running several very different meshes in one process
would muddy the memory numbers. Subprocess isolation gives each mesh a clean
slate.

What it reports per mesh, sorted by tetrahedron count:
    verts, tets          -- problem size (the x-axis of the scaling story)
    tetgen_s             -- one-off tetrahedralization time
    uncut fps            -- steady-state physics throughput (the clean scaling
                            metric; load-independent because our CG runs a
                            fixed iteration count)
    GPU state MB         -- Taichi field footprint (should grow ~linearly)
    host RSS MB          -- process resident memory

By default the sweep runs the FULL pipeline per mesh (uncut -> cut -> settle),
so the table has the before / during / after-cut columns the results slide
needs. A cut that misses or fails on some mesh is recorded (during/after shown
as n/a) and does not abort the sweep. Pass --no-cut for a quick uncut-only
pass (physics throughput and memory only), which is faster and more robust
when you just want the scaling curve.

Usage:
    python tools/bench_scaling.py --out scaling.csv --json scaling.json
    python tools/bench_scaling.py --no-cut             # uncut + memory only, fast
"""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path


# Each entry is (mesh, tet_scale, label). tet_scale > 1 coarsens the interior,
# but the delivered sweep uses seven distinct meshes at tet_scale 1.0 and the
# bunny appears once. An earlier list anchored a same-geometry pair by listing
# the bunny at two resolutions; that is no longer what this runs.
# Edit freely -- the sweep just runs whatever is listed.
# Distinct-size ladder (the target_faces per mesh live in bench_fem_pipeline's
# MESH_CONFIG). Ascending toward the bunny, which is the largest / stress test.
DEFAULT_CONFIGS = [
    ('liver-smooth',    1.0, 'liver'),
    ('sphere',          1.0, 'sphere'),
    ('cow',             1.0, 'cow'),
    ('teapot',          1.0, 'teapot'),
    ('dragon',          1.0, 'dragon'),
    ('Armadillo',       1.0, 'armadillo'),
    ('_bunny_jacobson', 1.0, 'bunny (stress)'),
]

BENCH = Path(__file__).parent / 'bench_fem_pipeline.py'


def run_one(mesh: str, tet_scale: float, cg_iters: int, do_cut: bool) -> dict | None:
    """Run bench_fem_pipeline.py for one config in a fresh process; parse its JSON."""
    with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as tf:
        tmp = Path(tf.name)
    cmd = [sys.executable, str(BENCH),
           '--mesh', mesh,
           '--tet_scale', str(tet_scale),
           '--cg_iters', str(cg_iters),
           '--json', str(tmp)]
    if not do_cut:
        cmd.append('--no_cut')

    print(f"\n{'#'*78}\n# {mesh}  tet_scale={tet_scale}  (cut={do_cut})\n{'#'*78}",
          flush=True)
    # Inherit stdout/stderr so the per-run progress is visible live.
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        print(f"  [scaling] run FAILED (exit {proc.returncode}) -- recording as error",
              flush=True)
        return None
    try:
        data = json.loads(tmp.read_text())
    except (OSError, json.JSONDecodeError) as e:
        print(f"  [scaling] could not read result JSON: {e}", flush=True)
        return None
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
    return data


def _row_from(data: dict, label: str) -> dict:
    """Flatten one bench JSON into the columns the scaling table needs."""
    uncut = data.get('uncut')    or {}
    cut   = data.get('cutting')  or {}
    settle = data.get('settling') or {}
    mem_i = data.get('mem_after_init') or {}
    return {
        'label':        label,
        'verts':        data.get('n_verts'),
        'tets':         data.get('n_tets'),
        'tetgen_s':     data.get('tetgen_s'),
        'before_fps':   uncut.get('block_fps'),    # at rest, pre-cut
        'during_fps':   cut.get('block_fps'),      # while the blade sweeps
        'after_fps':    settle.get('block_fps'),   # settled, post-cut
        'cut_setup_s':  data.get('cut_setup_s'),
        'gpu_state_mb': mem_i.get('fields_mb'),
        'host_rss_mb':  mem_i.get('rss_mb'),
    }


def main():
    p = argparse.ArgumentParser(description='FEM pipeline scaling sweep')
    p.add_argument('--cg_iters', type=int, default=25,
                   help='CG iterations, matching the rest of the benchmarks (default 25)')
    p.add_argument('--no-cut', dest='no_cut', action='store_true',
                   help='Uncut phase only (fast). Default runs the full cut pipeline so '
                        'the before/during/after-cut columns are populated.')
    p.add_argument('--out', default=None, help='Write the table as CSV to this path')
    p.add_argument('--json', default=None, help='Write all rows as JSON to this path')
    args = p.parse_args()

    do_cut = not args.no_cut

    rows = []
    for mesh, tet_scale, label in DEFAULT_CONFIGS:
        data = run_one(mesh, tet_scale, args.cg_iters, do_cut)
        if data is None:
            rows.append({'label': label, 'verts': None, 'tets': None,
                         'error': True})
            continue
        rows.append(_row_from(data, label))

    # Sort by tet count so the table reads as a scaling curve. Failed rows
    # (tets is None) sink to the bottom.
    rows.sort(key=lambda r: (r.get('tets') is None, r.get('tets') or 0))

    # --- Printed table: one row per mesh, before/during/after-cut fps ---
    # This IS the results-slide table the professor asked for.
    print("\n" + "=" * 96)
    print("SCALING SUMMARY  (one row per mesh, sorted by tetrahedron count)")
    print("=" * 96)
    hdr = (f"{'mesh':16s} {'verts':>9s} {'tets':>9s} "
           f"{'before':>8s} {'during':>8s} {'after':>8s} "
           f"{'setup s':>8s} {'GPU MB':>8s}")
    print(hdr)
    print(f"{'':16s} {'':>9s} {'':>9s} {'(fps)':>8s} {'(fps)':>8s} {'(fps)':>8s}")
    print("-" * len(hdr))
    for r in rows:
        if r.get('error'):
            print(f"{r['label']:16s} {'FAILED':>9s}")
            continue
        print(f"{r['label']:16s} "
              f"{r['verts']:>9,} {r['tets']:>9,} "
              f"{_fmt(r['before_fps'], 8, 1)} "
              f"{_fmt(r['during_fps'], 8, 1)} "
              f"{_fmt(r['after_fps'], 8, 1)} "
              f"{_fmt(r['cut_setup_s'], 8, 2)} "
              f"{_fmt(r['gpu_state_mb'], 8, 1)}")

    # --- Deck-ready scaling read: how memory and throughput track size ---
    ok = [r for r in rows if not r.get('error') and r.get('tets')]
    if len(ok) >= 2:
        lo, hi = ok[0], ok[-1]
        print("\nScaling read (smallest vs largest):")
        print(f"  {lo['label']} ({lo['tets']:,} tets): "
              f"{_fmt(lo['before_fps'], 0, 1)} fps at rest, "
              f"{_fmt(lo['gpu_state_mb'], 0, 1)} MB GPU")
        print(f"  {hi['label']} ({hi['tets']:,} tets): "
              f"{_fmt(hi['before_fps'], 0, 1)} fps at rest, "
              f"{_fmt(hi['gpu_state_mb'], 0, 1)} MB GPU")
        if lo.get('gpu_state_mb') and hi.get('gpu_state_mb'):
            tet_ratio = hi['tets'] / lo['tets']
            mem_ratio = hi['gpu_state_mb'] / lo['gpu_state_mb']
            print(f"  {tet_ratio:.1f}x the tets -> {mem_ratio:.1f}x the GPU memory "
                  f"({'~linear' if 0.7 < mem_ratio / tet_ratio < 1.3 else 'non-linear'})")

    if args.out:
        cols = ['label', 'verts', 'tets', 'tetgen_s', 'before_fps', 'during_fps',
                'after_fps', 'cut_setup_s', 'gpu_state_mb', 'host_rss_mb']
        with open(args.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"\nWrote {args.out}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))
        print(f"Wrote {args.json}")


def _fmt(v, width, prec):
    """Right-aligned float in `width`, or 'n/a' in the same width. width=0 = no pad."""
    if v is None:
        return f"{'n/a':>{width}}" if width else 'n/a'
    return f"{v:>{width}.{prec}f}" if width else f"{v:.{prec}f}"


if __name__ == '__main__':
    main()
