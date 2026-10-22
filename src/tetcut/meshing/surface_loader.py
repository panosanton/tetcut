"""
Surface-mesh loading, including USD.

pyGandalf's `MeshLib.build()` dispatches on file extension, and its USD branch
is unreachable: the body sits behind `if False:` and the branch ends in
`raise NotImplementedError()`. The parser it would have called,
`MeshLib._parse_usd`, is fully implemented -- only the call site is dead. So
USD assets cannot be loaded through the stock API even though the capability
is present.

Rather than patch pyGandalf, `load_surface_mesh` below dispatches itself: OBJ
and the other trimesh-readable formats are delegated to `MeshLib.build()`
unchanged, while USD is assembled here from the stock `_parse_usd` output. The
result is registered in `MeshLib`'s caches exactly as `build()` would, so
`MeshLib.get(name)` and the rest of the framework behave identically for both
paths.

Three details the dead branch would have got wrong, handled here:

* **Quad faces.** USD meshes commonly carry quads; they are triangulated as
  two triangles per quad (the dead code did this correctly and it is kept).
* **Missing or mismatched normals.** `UsdGeom` normals are optional, and when
  present they may be face-varying rather than one per vertex. The dead branch
  assigned them unconditionally, which yields a length mismatch against the
  vertex array. Here they are validated and recomputed with trimesh when they
  do not match, mirroring what the OBJ path gets from trimesh anyway.
* **Missing UVs.** `_parse_usd` returns `None` when a mesh has no
  `texCoord2f[]` primvar; the dead branch called `np.asarray` on it
  regardless.
"""

import os
from pathlib import Path

import numpy as np
import trimesh

from pyGandalf.utilities.mesh_lib import MeshLib, MeshInstance
from pyGandalf.utilities.definitions import MODELS_PATH


def load_surface_mesh(name: str, path) -> MeshInstance:
    """Load a surface mesh by path and register it with `MeshLib`.

    Dispatches USD to `_load_usd_mesh` and everything else to the stock
    `MeshLib.build()`. Returns the `MeshInstance` either way.
    """
    path = Path(path)
    if '.usd' in path.name:
        return _load_usd_mesh(name, path)
    return MeshLib().build(name, path)


def is_usd(path) -> bool:
    """True when `path` looks like a USD asset (.usd, .usda, .usdc, .usdz)."""
    return '.usd' in Path(path).name


def _load_usd_mesh(name: str, path: Path) -> MeshInstance:
    """Assemble a `MeshInstance` from a USD file via stock `_parse_usd`."""
    lib = MeshLib()
    filename = str(path)

    # Same cache contract as MeshLib.build(): a second request for the same
    # file returns the cached instance and just re-points the name.
    cached = lib.meshes.get(filename)
    if cached is not None:
        lib.meshes_names[name] = filename
        return cached

    submeshes, face_vertex_count = lib._parse_usd(name, filename)
    if not submeshes:
        raise ValueError(f"no UsdGeom.Mesh prim found in {filename}")
    mesh = submeshes[0]          # as the stock branch intended: first mesh only

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    indices = _triangulate(mesh.indices, face_vertex_count, filename)
    normals = _vertex_normals(mesh.normals, vertices, indices)
    texcoords = (np.asarray(mesh.texcoords, dtype=np.float32)
                 if mesh.texcoords is not None else None)

    rel_path = Path(os.path.relpath(path, MODELS_PATH))
    instance = MeshInstance(name, rel_path, vertices, indices, normals, texcoords)
    lib.meshes_names[name] = filename
    lib.meshes[filename] = instance
    return instance


def _triangulate(indices, face_vertex_count: int, filename: str) -> np.ndarray:
    """Return an (F, 3) index array from USD face-vertex indices."""
    if indices is None:
        raise ValueError(f"{filename} has no face-vertex indices")
    indices = np.asarray(indices, dtype=np.uint32)

    if face_vertex_count == 3:
        return indices.reshape(-1, 3)

    if face_vertex_count == 4:
        quads = indices.reshape(-1, 4)
        # Split each quad (a, b, c, d) into (a, b, c) and (c, d, a).
        return np.concatenate([quads[:, [0, 1, 2]], quads[:, [2, 3, 0]]]).astype(np.uint32)

    raise ValueError(
        f"{filename}: unsupported face_vertex_count={face_vertex_count} "
        f"(only triangles and quads are handled)")


def _vertex_normals(normals, vertices: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Per-vertex normals, recomputed when USD does not supply usable ones.

    USD normals are optional and may be face-varying, in which case there is
    one per face-vertex rather than one per vertex and the array cannot be
    used as-is. Only an exact per-vertex match is trusted.
    """
    if normals is not None:
        normals = np.asarray(normals, dtype=np.float32)
        if normals.shape == vertices.shape:
            return normals
    return np.asarray(
        trimesh.Trimesh(vertices=vertices, faces=indices, process=False).vertex_normals,
        dtype=np.float32)
