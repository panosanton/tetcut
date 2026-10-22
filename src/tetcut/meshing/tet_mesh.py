"""
Tetrahedral mesh container and GPU normal computation.

`TetrahedralMeshInstance` holds a volumetric mesh (vertices + tetrahedra) and
extracts renderable surfaces from it. It is the tetcut counterpart to
pyGandalf's surface-only `MeshInstance`, which it returns from
`extract_surface()` so the result can be handed straight to the renderer.

Moved out of `pyGandalf/utilities/mesh_lib.py` so that pyGandalf itself stays
unmodified; see `tetcut.meshing.build.build_tetrahedral` for the loader.
"""

import numpy as np
import taichi as ti

from pyGandalf.utilities.mesh_lib import MeshInstance

class TetrahedralMeshInstance:
    def __init__(self, name, path, vertices, tetrahedra):
        self.name = name
        self.path = path
        self.vertices = vertices        # Nx3 array of vertex positions
        self.tetrahedra = tetrahedra    # Mx4 array of tet indices

    def extract_surface(self) -> 'MeshInstance':
        """
        Extract only the outer surface triangles from the tetrahedral mesh.

        Boundary faces are those that appear in exactly one tetrahedron.
        Each face's winding order is corrected so normals point outward:
        the face normal is checked against the opposite vertex of its tet —
        if it points toward the interior, the winding is flipped.

        Returns:
            MeshInstance with surface triangles and smooth vertex normals
        """
        print(f"Extracting surface from {len(self.tetrahedra):,} tetrahedra...")

        # face_combos[i] are the 3 local indices making up face i of a tet.
        # opposite[i] is the local index of the vertex NOT in face i.
        face_combos = np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]], dtype=np.int32)
        opposite    = np.array([3, 2, 1, 0], dtype=np.int32)

        # all_faces[i]    — global vertex indices of face i  (N_tets*4, 3)
        # all_opposite[i] — global index of the opposite vertex for face i  (N_tets*4,)
        all_faces    = self.tetrahedra[:, face_combos].reshape(-1, 3)
        all_opposite = self.tetrahedra[:, opposite].reshape(-1)

        # Find boundary faces (appear in exactly one tet)
        all_faces_sorted = np.sort(all_faces, axis=1)
        _, inverse_indices, counts = np.unique(
            all_faces_sorted, axis=0, return_inverse=True, return_counts=True
        )
        is_boundary = counts[inverse_indices] == 1

        surface_faces    = all_faces[is_boundary].copy()     # (M, 3)
        surface_opposite = all_opposite[is_boundary]         # (M,)

        # Fix winding order: normal must point AWAY from the opposite vertex.
        v0  = self.vertices[surface_faces[:, 0]]
        v1  = self.vertices[surface_faces[:, 1]]
        v2  = self.vertices[surface_faces[:, 2]]
        opp = self.vertices[surface_opposite]

        face_normal = np.cross(v1 - v0, v2 - v0)           # (M, 3), unnormalised
        to_interior = opp - v0                               # points into the tet

        # If dot > 0 the normal faces inward — swap two vertices to flip it
        inward = np.sum(face_normal * to_interior, axis=1) > 0
        surface_faces[inward] = surface_faces[inward][:, [0, 2, 1]]

        surface_triangles = surface_faces.astype(np.uint32)

        print(f"  Surface faces: {len(surface_triangles):,} ({inward.sum()} windings corrected)")
        print(f"  Computing normals...")
        normals = _compute_normals_taichi(self.vertices, surface_triangles)

        return MeshInstance(
            name=f"{self.name}_surface",
            path=self.path,
            vertices=self.vertices,
            indices=surface_triangles,
            normals=normals,
            texcoords=np.zeros((len(self.vertices), 2), dtype=np.float32)
        )

    # ------------------------------------------------------------------
    # LEGACY — kept for reference only.
    # These methods were written to visualise interior tetrahedra by
    # duplicating surface vertices so each region could have independent
    # normals.  The duplication made TetGen report non-manifold input
    # whenever those meshes were reused.  Current rendering uses plain
    # boundary-face extraction (extract_surface above) with no vertex
    # duplication.
    # ------------------------------------------------------------------

    def extract_all_faces(self) -> 'MeshInstance':
        """
        Extract all triangular faces from tetrahedra using shared vertices.

        Efficient method for static visualization - uses existing vertex array
        and creates triangle indices pointing to those vertices.
        Normals are averaged across all triangles sharing a vertex.

        Returns:
            MeshInstance with all tetrahedral faces as triangles
        """
        print(f"Extracting faces from {len(self.tetrahedra):,} tetrahedra...")

        # Each tetrahedron has 4 triangular faces
        all_triangles = []

        for tet in self.tetrahedra:
            v0, v1, v2, v3 = tet

            # Extract 4 triangular faces (indices into original vertex array)
            faces = [
                [v0, v1, v2],
                [v0, v1, v3],
                [v0, v2, v3],
                [v1, v2, v3],
            ]
            all_triangles.extend(faces)

        indices = np.array(all_triangles, dtype=np.uint32)

        # Compute normals using Taichi GPU acceleration
        print(f"Computing normals for {len(indices):,} triangles...")
        normals = _compute_normals_taichi(self.vertices, indices)

        # Create MeshInstance using original vertices (no duplication)
        mesh = MeshInstance(
            name=f"{self.name}_all_faces",
            path=self.path,
            vertices=self.vertices,
            indices=indices,
            normals=normals,
            texcoords=np.zeros((len(self.vertices), 2), dtype=np.float32)
        )

        print(f"Created mesh: {len(self.vertices):,} vertices, {len(indices):,} triangles")
        return mesh

    def extract_interior_and_surface_hybrid(self) -> 'MeshInstance':
        """
        Extract tetrahedral faces with hybrid approach for optimal lighting.

        This method creates two separate parts:
        1. Interior faces: Uses original vertices, excludes boundary faces
        2. Surface shell: Duplicated vertices with smooth surface normals

        This avoids normal blending between surface and interior while being
        more efficient than full vertex duplication.

        Uses NumPy vectorization for optimal performance.

        Returns:
            MeshInstance with interior + surface shell (no boundary face overlap)
        """
        if self.original_surface_mesh is None:
            print("WARNING: No original surface mesh available. Falling back to standard extraction.")
            return self.extract_all_faces()

        print(f"Extracting hybrid interior+surface mesh from {len(self.tetrahedra):,} tetrahedra...")

        # Step 1: Generate all faces from all tetrahedra using NumPy vectorization
        tetrahedra = self.tetrahedra  # Shape: (N, 4)

        # Face index combinations for a tetrahedron [v0, v1, v2, v3]
        face_indices = np.array([
            [0, 1, 2],  # Face 0
            [0, 1, 3],  # Face 1
            [0, 2, 3],  # Face 2
            [1, 2, 3]   # Face 3
        ], dtype=np.int32)

        # Extract all faces: (N_tets, 4, 3) -> (N_tets * 4, 3)
        # For each tet, get its 4 faces
        all_faces = tetrahedra[:, face_indices].reshape(-1, 3)

        # Sort each face for consistent comparison
        all_faces_sorted = np.sort(all_faces, axis=1)

        # Step 2: Find unique faces and count occurrences
        print("  Identifying boundary and interior faces...")
        unique_faces, inverse_indices, counts = np.unique(
            all_faces_sorted, axis=0, return_inverse=True, return_counts=True
        )

        # Boundary faces appear once, interior faces appear twice
        boundary_mask = counts == 1
        interior_mask = counts == 2

        # Map back to original face list
        is_boundary = boundary_mask[inverse_indices]
        is_interior = interior_mask[inverse_indices]

        # Extract interior faces (use original unsorted order)
        interior_triangles = all_faces[is_interior]

        num_boundary = is_boundary.sum()
        num_interior = is_interior.sum()

        print(f"  Boundary faces: {num_boundary:,}")
        print(f"  Interior faces: {num_interior:,}")

        # Step 3: Create duplicated surface vertices and triangles
        num_original_verts = len(self.vertices)
        num_surface_verts = len(self.original_surface_mesh.vertices)

        surface_vertices = self.original_surface_mesh.vertices.copy()
        surface_normals = self.original_surface_mesh.normals.copy()

        # Offset surface triangle indices
        vertex_offset = num_original_verts
        surface_triangles = self.original_surface_mesh.indices + vertex_offset

        # Step 4: Combine everything using NumPy vstack/concatenate
        all_vertices = np.vstack([self.vertices, surface_vertices]).astype(np.float32)
        all_indices = np.vstack([interior_triangles, surface_triangles]).astype(np.uint32)

        # Step 5: Compute normals
        print(f"  Computing normals for interior vertices...")
        normals = np.zeros((len(all_vertices), 3), dtype=np.float32)

        # Compute normals for interior triangles only
        if len(interior_triangles) > 0:
            interior_normals = _compute_normals_taichi(self.vertices, interior_triangles.astype(np.uint32))
            normals[:num_original_verts] = interior_normals

        # Copy smooth normals for duplicated surface vertices
        normals[vertex_offset:] = surface_normals

        # Create final mesh
        mesh = MeshInstance(
            name=f"{self.name}_hybrid",
            path=self.path,
            vertices=all_vertices,
            indices=all_indices,
            normals=normals,
            texcoords=np.zeros((len(all_vertices), 2), dtype=np.float32)
        )

        print(f"Created hybrid mesh:")
        print(f"  Total vertices: {len(all_vertices):,} (original: {num_original_verts:,}, duplicated surface: {num_surface_verts:,})")
        print(f"  Total triangles: {len(all_indices):,} (interior: {len(interior_triangles):,}, surface: {len(surface_triangles):,})")

        return mesh



@ti.kernel
def _accumulate_normals_kernel(vertices: ti.types.ndarray(), indices: ti.types.ndarray(), normals: ti.types.ndarray()):
    """
    Taichi kernel to accumulate face normals for each vertex (parallel on GPU)
    """
    for tri_idx in range(indices.shape[0]):
        # Get vertex indices
        v0 = indices[tri_idx, 0]
        v1 = indices[tri_idx, 1]
        v2 = indices[tri_idx, 2]

        # Get vertex positions
        p0 = ti.Vector([vertices[v0, 0], vertices[v0, 1], vertices[v0, 2]])
        p1 = ti.Vector([vertices[v1, 0], vertices[v1, 1], vertices[v1, 2]])
        p2 = ti.Vector([vertices[v2, 0], vertices[v2, 1], vertices[v2, 2]])

        # Compute edges
        edge1 = p1 - p0
        edge2 = p2 - p0

        # Compute cross product (face normal, not normalized yet)
        normal = edge1.cross(edge2)

        # Accumulate (add) to all 3 vertices using atomic operations
        # This averages normals across all triangles sharing a vertex
        ti.atomic_add(normals[v0, 0], normal[0])
        ti.atomic_add(normals[v0, 1], normal[1])
        ti.atomic_add(normals[v0, 2], normal[2])

        ti.atomic_add(normals[v1, 0], normal[0])
        ti.atomic_add(normals[v1, 1], normal[1])
        ti.atomic_add(normals[v1, 2], normal[2])

        ti.atomic_add(normals[v2, 0], normal[0])
        ti.atomic_add(normals[v2, 1], normal[1])
        ti.atomic_add(normals[v2, 2], normal[2])


@ti.kernel
def _normalize_normals_kernel(normals: ti.types.ndarray()):
    """
    Taichi kernel to normalize accumulated normals (parallel on GPU)
    """
    for i in range(normals.shape[0]):
        normal = ti.Vector([normals[i, 0], normals[i, 1], normals[i, 2]])
        length = normal.norm()
        if length > 1e-6:
            normal = normal / length
            normals[i, 0] = normal[0]
            normals[i, 1] = normal[1]
            normals[i, 2] = normal[2]


def _compute_normals_taichi(vertices: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """
    Compute smooth vertex normals using Taichi GPU acceleration

    Averages face normals for all triangles sharing each vertex,
    resulting in smooth shading.

    Args:
        vertices: (N, 3) array of vertex positions
        indices: (M, 3) array of triangle indices

    Returns:
        (N, 3) array of averaged vertex normals
    """
    normals = np.zeros_like(vertices, dtype=np.float32)

    # Step 1: Accumulate face normals for each vertex (GPU parallel)
    _accumulate_normals_kernel(vertices, indices, normals)

    # Step 2: Normalize the accumulated normals (GPU parallel)
    _normalize_normals_kernel(normals)

