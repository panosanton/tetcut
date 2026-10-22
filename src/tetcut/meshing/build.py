"""
Loading a surface mesh and tetrahedralizing it.

`build_tetrahedral` was previously a classmethod on pyGandalf's `MeshLib`. It
only ever used that class to load the surface mesh, so it lives here as a
plain function and pyGandalf needs no modification. Loading goes through
`tetcut.meshing.surface_loader`, which also restores USD support.
"""

from pathlib import Path

from tetcut.meshing.surface_loader import load_surface_mesh
from tetcut.meshing.tet_generator import generate_tetrahedral_mesh


def build_tetrahedral(name: str, surface_mesh_path: Path,
                      target_faces: int = None, tet_scale: float = 1.0):
    """Load a surface mesh and return a `TetrahedralMeshInstance`.

    name              key the surface mesh is registered under in MeshLib
    surface_mesh_path OBJ/USD file to load
    target_faces      optional decimation target applied before tetrahedralization
    tet_scale         interior tet size relative to the surface (larger = fewer tets)
    """
    # load_surface_mesh adds USD support, which pyGandalf's MeshLib.build()
    # cannot provide (its USD branch is unreachable); OBJ is delegated to it.
    surface_mesh = load_surface_mesh(name, surface_mesh_path)
    return generate_tetrahedral_mesh(surface_mesh,
                                     target_faces=target_faces,
                                     tet_scale=tet_scale)
