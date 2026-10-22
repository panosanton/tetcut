# tetcut

Interactive GPU cutting of tetrahedral meshes with corotational FEM, built as
an extension package for [pyGandalf](https://github.com/papagiannakis/pyGandalf).

pyGandalf is imported as a dependency and is **never modified**: everything
this project adds lives in `src/tetcut/`, including its own shaders, meshes and
camera controller. A stock pyGandalf checkout works unchanged.

## What it does

A surface mesh (OBJ or USD) is tetrahedralized with TetGen, simulated on the GPU with
a corotational FEM solver written in Taichi, and cut progressively by a moving
blade: the cut surface is revealed as the blade advances, and further cuts can
be made on the already-cut result. The same physics runs headless for batch
dataset generation.

## Layout

    src/tetcut/
      meshing/     surface -> tetrahedral mesh (TetGen), mesh containers
      fem/         corotational FEM solver on the GPU (Taichi)
      cutting/     plane-tet splitting, seam duplication, surface classification
      methods/     the backend-agnostic SimulationMethod API and its backends
      render/      ECS simulation system, camera controller, pick inspector
      viz/         exploded-view visualisation
      headless.py  physics-only runner for batch runs
      assets/      shaders and meshes shipped with the package
    examples/      runnable demos
    tests/         unit tests

## Install

pyGandalf has no PyPI release, so install it first from a checkout, then this
package. Both editable:

    pip install -e path/to/pyGandalf
    pip install -e path/to/tetcut

## Run

    python examples/fem_cut.py --mesh _bunny_jacobson --debug-colors

Press `B` to start the blade, `Ctrl+Left-click` to inspect a face, `Z` for
wireframe, `H` for flat shading. See `examples/fem_cut.py --help` for the rest.

## Relationship to pyGandalf

`tetcut` uses only pyGandalf's public extension points: it registers its own
`System` and `Component` subclasses, loads its own shaders and meshes through
the standard libraries, and subclasses `CameraControllerSystem`. Two upstream
defects were found while building it. Both are worked around inside tetcut
rather than by patching pyGandalf, and both are worth reporting upstream.

**USD loading is unreachable.** `MeshLib.build()` dispatches `.usd*` files into
a branch whose body sits behind `if False:` and which ends in
`raise NotImplementedError()`, so no USD asset can be loaded through the stock
API. The parser itself, `MeshLib._parse_usd`, is complete; only the call site
is dead. `tetcut.meshing.surface_loader` drives that parser directly and adds
the three things the dead branch would still have got wrong: quad
triangulation, recomputing normals when USD supplies none or supplies
face-varying ones that do not match the vertex count, and tolerating a mesh
with no UV primvar. Verified on a 72k-vertex `.usdc` bunny, which stock
pyGandalf refuses to load.

**Camera rotation scales with frame time.** `dx *= ... * ts` makes look
sensitivity depend on frame rate, so at 20 fps a small mouse movement swings
the camera several times further than at 60 fps. `render/camera_controller.py`
subclasses the controller and uses a fixed reference frame time instead.
