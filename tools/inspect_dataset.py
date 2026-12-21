"""
Quick inspection of a dataset .npz file, from either exporter and either
backend. Spring-mass files carry a spring network (edges, rest lengths, break
distances); FEM files carry the tet mesh and a seam-separation schedule
instead, so the backend is detected from the keys present rather than assumed.

Usage:  python tools/inspect_dataset.py dataset/run_000000.npz
"""
import sys
import numpy as np
from pathlib import Path

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('dataset/run_000000.npz')
d    = np.load(path, allow_pickle=False)

print(f"\nFile: {path}")
print("=" * 60)
for key in d.files:
    arr = d[key]
    if arr.dtype.kind in ('U', 'S'):
        print(f"  {key:20s}  text    = {str(arr)[:60]}")
    elif arr.ndim == 0:
        print(f"  {key:20s}  scalar  = {arr.item()}")
    else:
        has_nan = np.isnan(arr.astype(float)).any() if arr.dtype.kind == 'f' else False
        has_inf = np.isinf(arr.astype(float)).any() if arr.dtype.kind == 'f' else False
        extra   = ''
        if has_nan: extra += '  *** NaN ***'
        if has_inf and key != 'spring_break_at': extra += '  *** Inf ***'
        print(f"  {key:20s}  {str(arr.shape):18s}  {str(arr.dtype):8s}"
              f"  min={arr.min():.4g}  max={arr.max():.4g}{extra}")

print()

T = d['positions'].shape[0]
N = d['positions'].shape[1]

# Spring-mass files have a spring count; FEM files have tetrahedra instead.
if 'n_structural' in d.files:
    backend = 'spring_mass'
elif 'tetrahedra' in d.files:
    backend = 'fem'
else:
    backend = 'unknown'

print(f"Backend detected  : {backend}")
print(f"Trajectory length : {T} frames")
print(f"Vertices (N)      : {N}  (n_orig={d['n_orig'].item()}, "
      f"n_phys={d['n_phys'].item()})")

if 'edges' in d.files:
    E = d['edges'].shape[0]
    if backend == 'spring_mass':
        ns = int(d['n_structural'])
        print(f"Springs  (E)      : {E}  ({ns} structural + {E - ns} cutting)")
    else:
        print(f"Graph edges (E)   : {E}  (undirected edges of the tet mesh)")

if backend == 'fem':
    print(f"Tetrahedra        : {d['tetrahedra'].shape[0]:,}")
    if 'seam_separation' in d.files:
        seam = d['seam_separation']
        if len(seam):
            print(f"Seam pairs        : {len(seam)}  (separation scheduled "
                  f"between blade travel {seam[:, 2].min():.4f} "
                  f"and {seam[:, 2].max():.4f})")
        else:
            print("Seam pairs        : 0")

pos    = d['positions']
mag    = np.linalg.norm(pos - pos[0], axis=-1)
extent = float((pos[0].max(0) - pos[0].min(0)).max())

print()
print(f"Mesh extent       : {extent:.4f}")
print(f"Max displacement  : {mag.max():.4f}  ({100 * mag.max() / extent:.3f} pct "
      f"of extent, at frame {mag.max(1).argmax()}, "
      f"vertex {mag[mag.max(1).argmax()].argmax()})")
print(f"Mean final disp   : {mag[-1].mean():.4f}")

bp   = d['blade_progress']
rose = bp[bp > bp[0]]
print()
print(f"Blade progress    : {bp[0]:.4f} -> {bp[-1]:.4f}"
      + (f"  (first advance at {rose.min():.4f})" if len(rose) else ""))

if backend == 'spring_mass' and 'spring_break_at' in d.files:
    E  = d['edges'].shape[0]
    ns = int(d['n_structural'])
    nc = E - ns
    n_broken = int(np.isfinite(d['spring_break_at'][ns:]).sum())
    print(f"Cutting springs   : {nc} total, {n_broken} have a break distance")
elif backend == 'fem' and 'seam_separation' in d.files:
    seam = d['seam_separation']
    if len(seam):
        va = seam[:, 0].astype(np.int64)
        vb = seam[:, 1].astype(np.int64)
        g0 = np.linalg.norm(pos[0][va]  - pos[0][vb],  axis=-1)
        gT = np.linalg.norm(pos[-1][va] - pos[-1][vb], axis=-1)
        print(f"Seam separation   : mean gap {g0.mean():.5f} -> {gT.mean():.5f}, "
              f"max {gT.max():.5f}")

if 'run_params' in d.files:
    import json
    print()
    print(f"Run provenance    : {json.loads(str(d['run_params']))}")
