# tetcut

> **This is the canonical repository, and `master` is the branch to read.**
> All development happens here.
>
> `panosanton/pyGandalf` is a fork of
> [papagiannakis/pyGandalf](https://github.com/papagiannakis/pyGandalf) that
> carried an earlier version of this work under `thesis_utilities/`. It was
> frozen at `81f547d` when development moved here, and its 35 branches belong
> to that history rather than to this project. The pyGandalf that `tetcut`
> imports is a stock upstream checkout, never the fork.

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

pyGandalf has no PyPI release, so install it from a checkout first, then this
package. Both editable:

    git clone https://github.com/papagiannakis/pyGandalf
    pip install -e pyGandalf
    pip install -e tetcut

## Run

    python examples/fem_cut.py --mesh _bunny_jacobson --debug-colors

Press `B` to start the blade, `Ctrl+Left-click` to inspect a face, `Z` for
wireframe, `H` for flat shading. See `examples/fem_cut.py --help` for the rest.

## Testing

A verification suite answers the question none of the timing measurements
touch: not "does it blow up" but "does it compute elasticity correctly". A
simulation can be perfectly stable and consistently wrong.

Run it from the repository root, so `pyGandalf` resolves to the checkout you
installed rather than to wherever else an editable install points:

    python -m pytest tests -q                      # everything, ~3 minutes
    python -m pytest tests/test_patch_test.py -v   # one file
    python -m pytest tests -q -k "not cantilever"  # skip the slow one

It drives the solver directly: no window, no ECS, no rendering, so it runs
headless. `tests/README.md` says what each file establishes, which tolerances
are relative to what, and which tests assert a known defect on purpose.

For the measured tables rather than pass or fail, `python tools/verify_fem.py`.

### Porting to another platform or GPU backend

The suite is the right instrument for a port, with three caveats that are
properties of the backend rather than bugs in your changes.

**The profiler is CPU and CUDA only.** Taichi's `kernel_profiler` does not
cover Metal, Vulkan or OpenGL. So `--profile-kernels`, the `K` and `L` keys,
and `tools/bench_scatter_ablation.py` (which refuses to run with the profiler
off, by design) produce nothing off CUDA. The device-time and scatter-ablation
figures quoted in the write-up cannot be reproduced without it.

**Tolerances were tuned against CUDA in float32.** Every bound in the suite is
a fraction of the largest nodal force the same mesh produces under a 1 per cent
stretch, which makes them mesh-independent but not backend-independent.
`test_gpu_volumetric_matches_the_numpy_reference` compares the GPU kernel with
a float64 NumPy twin, and a different backend's rounding can miss a bound for
reasons that are not defects. Widening one with a recorded reason is a result;
widening it silently is not.

**Atomic float add is where the performance characteristics live.** The hot
loop accumulates per-element forces into shared vertices with atomic adds, and
on CUDA that is one fire-and-forget instruction, which is why the write-up
measures atomicity as costing nothing. Backends without native float atomics
emulate them, so the same loop can be the bottleneck there. A different
profile is expected, not a regression.

**Backend selection happens at import.** `src/tetcut/__init__.py` calls
`ti.init(arch=ti.gpu, ...)` before any caller's argparse can run, and `ti.gpu`
resolves CUDA, then Vulkan, then Metal, so what you get depends on what is
installed. To pin a backend, either edit that call or extend the `sys.argv`
sniff already used two lines above it for `--profile-kernels`.

The renderer itself needs nothing: pyGandalf asks for an OpenGL 4.1 core
context and sets `OPENGL_FORWARD_COMPAT` on Darwin, and every shader here is
`#version 330 core` or `410 core`, all within macOS's 4.1 ceiling.

## License

The source code is under the Apache License 2.0; see `LICENSE` and `NOTICE`.

That licence covers the code only. The 3D models bundled under
`src/tetcut/assets/models/` are third-party content with their own terms, and
several of them prohibit commercial use. Per-file sources, the Stanford 3D
Scanning Repository's terms and the citations it asks for are recorded in
[`src/tetcut/assets/models/PROVENANCE.md`](src/tetcut/assets/models/PROVENANCE.md).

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
