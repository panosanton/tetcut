"""
Verify that new mesh assets tetrahedralize cleanly.

Runs build_tetrahedral() on each candidate mesh and reports
vertex/tet counts, timing, and any failures.

Usage:
    python My_tests/verify_meshes.py
"""

import time
import traceback

from tetcut.meshing.build import build_tetrahedral
from tetcut.assets import models_path

# (filename, target_faces)
# target_faces=None uses the mesh as-is.
# Meshes with self-intersections or non-manifold geometry need a small
# target_faces to let the decimation step remove the bad polygons.
MESHES = [
    ("Armadillo_verysimplified.obj", None),
    ("sphere.obj",                   None),
    ("dragon_clean.obj",             1500),   # many segment/facet intersections -- decimate first
    ("liver-smooth.obj",             3500),   # 3 self-intersecting tris -- decimate first
    ("Armadillo_simplified.obj",     15000),  # 2 self-intersecting tris -- modest decimation
    ("_bunny_jacobson.obj",         15000),  # non-manifold verts -- decimate first
]

PAD = 32

print(f"{'Mesh':<{PAD}} {'target_f':>9} {'Verts':>8} {'Tets':>8} {'Time':>7}  Status")
print("-" * 73)

for filename, target_faces in MESHES:
    path  = models_path() / filename
    label = filename[:PAD-1].ljust(PAD)
    tf    = str(target_faces) if target_faces else 'none'
    t0    = time.perf_counter()
    try:
        mesh    = build_tetrahedral(
                      filename.replace('.obj', ''), path,
                      target_faces=target_faces)
        elapsed = time.perf_counter() - t0
        print(f"{label} {tf:>9} {len(mesh.vertices):>8,} {len(mesh.tetrahedra):>8,} "
              f"{elapsed:>6.1f}s  OK")
    except Exception:
        elapsed = time.perf_counter() - t0
        print(f"{label} {tf:>9} {'---':>8} {'---':>8} {elapsed:>6.1f}s  FAILED")
        traceback.print_exc()
    print()
