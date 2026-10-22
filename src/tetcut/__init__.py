"""
tetcut - interactive GPU cutting of tetrahedral meshes for pyGandalf.

An extension package: pyGandalf is imported as a dependency and is never
modified. The pieces are

    tetcut.meshing   surface -> tetrahedral mesh (TetGen), mesh containers
    tetcut.fem       corotational FEM solver on the GPU (Taichi)
    tetcut.cutting   plane-tet splitting, seam duplication, topology helpers
    tetcut.methods   the backend-agnostic SimulationMethod API and backends
    tetcut.render    the ECS simulation system and the pick/debug inspector
    tetcut.viz       exploded-view visualisation of tetrahedral meshes
    tetcut.headless  physics-only runner for batch dataset generation
    tetcut.assets    shaders and meshes shipped with the package

Taichi is initialised HERE, once. Importing any submodule runs this module
first, so every kernel sees the same backend configuration. `--profile-kernels`
is sniffed from argv because ti.init must run before a caller's argparse.
"""

import sys

import taichi as ti

PROFILE_KERNELS = "--profile-kernels" in sys.argv

ti.init(arch=ti.gpu, default_fp=ti.f32, log_level=ti.WARN,
        kernel_profiler=PROFILE_KERNELS, offline_cache=True)

from tetcut.meshing.build import build_tetrahedral
from tetcut.meshing.surface_loader import load_surface_mesh
from tetcut.meshing.tet_mesh import TetrahedralMeshInstance
from tetcut.meshing.tet_generator import (generate_tetrahedral_mesh,
                                          analyze_tetrahedral_mesh)
from tetcut.methods.simulation_method import (SimulationMethod, SpringMassMethod,
                                              FEMMethod, NeuralMethod)

__all__ = [
    'build_tetrahedral',
    'load_surface_mesh',
    'TetrahedralMeshInstance',
    'generate_tetrahedral_mesh',
    'analyze_tetrahedral_mesh',
    'SimulationMethod',
    'SpringMassMethod',
    'FEMMethod',
    'NeuralMethod',
    'PROFILE_KERNELS',
]
