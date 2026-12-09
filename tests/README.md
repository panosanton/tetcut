# FEM verification suite

Answers a question none of the project's other measurements touch: not "does it
blow up" but "does it compute elasticity correctly". A simulation can be
perfectly stable and consistently wrong.

Run from the repository root, so `pyGandalf` resolves to this checkout rather
than to wherever the editable install points:

    python -m pytest tests -q                       # everything
    python -m pytest tests/test_patch_test.py -v    # one file
    python -m pytest tests -q -k "not cantilever"    # skip the slow one

The suite drives `_FEMSimulator` directly: no window, no ECS, no rendering.
Roughly 3 minutes in full, most of it the cantilever.

Every file in this directory belongs to this work. pyGandalf's own tests are
not vendored here; they live in the pyGandalf checkout, and the graphics ones
among them fail headless because they need a live GL or WGPU context, which is
pre-existing and unrelated to anything here.

## Files

| file | what it establishes |
|---|---|
| `femkit.py` | helpers: Kuhn grid meshes, rigid/affine transforms, a float64 NumPy twin of the force model, sparse stiffness assembly, a static solver |
| `test_rigid_invariance.py` | a rigid motion produces no force (the defining property of corotational elasticity) |
| `test_patch_test.py` | a uniform deformation is reproduced exactly and interior nodes carry no net force (the assembly is correct) |
| `test_stiffness_operator.py` | `K` is symmetric and `-K` is positive definite, so CG is valid; and `K` omits `dR/dF` |
| `test_material_model.py` | what material the model realises, on both sides of the volumetric term: with it off, `nu_eff = 0` and `E_eff = E/(1+nu)` whatever ratio is requested; with it on, the requested `(E, nu)` are realised and a real Poisson effect appears |
| `test_tangent_psd_projection.py` | the exact corotational tangent makes the system indefinite, the per-element projection restores definiteness without losing accuracy, and clamping at the published threshold of 2 would not be enough |
| `test_degeneracy.py` | force error against element aspect ratio, with the crossover where an element stops carrying physics |
| `test_cantilever.py` | deflection under self-weight converges to Euler-Bernoulli, so `E` is calibrated |

For the tables rather than pass/fail, run `python tools/verify_fem.py`, which
prints what each check measured instead of asserting it. The written-up
interpretation lives in the thesis repository, which is separate from this one
and may not be available to you.

## The harness default is not the product default

`femkit.make_sim` takes `volumetric=False`, so a test that does not pass the
flag is exercising the **lambda = 0** material. The delivered system is the
other way round: `_FEMSimulator` takes `volumetric=True`
(`src/tetcut/fem/simulator.py`), `FEMMethod` documents the same default, and
`examples/fem_cut.py` passes it. Each test passes the flag it is about, by
design, but the consequence is that reading a test in isolation tells you
nothing about what the application runs with. Check the call, not the name.

## Backends: what the suite can and cannot tell you

The suite runs on whatever backend `ti.init(arch=ti.gpu, ...)` resolves to in
`src/tetcut/__init__.py`, which is CUDA, then Vulkan, then Metal, decided at
import time before any caller's argparse.

Three things are properties of the backend rather than of the code, and matter
if you are porting:

**`kernel_profiler` is CPU and CUDA only.** Metal, Vulkan and OpenGL are not
covered, so `--profile-kernels`, the `K` and `L` keys and
`tools/bench_scatter_ablation.py` yield nothing elsewhere. The ablation script
aborts deliberately when the profiler is off rather than reporting a figure it
cannot measure.

**Tolerances are relative to force, not to backend.** They are
mesh-independent by construction and were still tuned against CUDA in
float32. `test_gpu_volumetric_matches_the_numpy_reference` compares the GPU
kernel against the float64 NumPy twin in `femkit`, and another backend's
rounding can miss a bound without anything being wrong. Record the reason if
you widen one.

**Atomic float add carries the performance story.** The force scatter uses
atomic adds into shared vertices. On CUDA that is one fire-and-forget
instruction, which is why atomicity measures as free here; a backend that
emulates float atomics will not behave that way, and the scatter can become
the bottleneck. That is a different machine, not a regression.

## Two conventions worth knowing before editing

**Tolerances are relative, never absolute.** Every bound is a fraction of the
largest nodal force the same mesh produces under a 1% uniform stretch. An
absolute force bound would depend on `mu`, on mesh size and on element volume,
and would silently become meaningless when any of those changed.

**Some tests assert a defect on purpose.** `test_jacobian_omits_the_rotation_derivative`
and the `test_material_model` tests encode behaviour that is wrong but known and
documented. If someone adds the volumetric term or the rotation derivative,
those tests are *supposed* to fail, as a prompt to update the thesis text that
depends on them. Each says so in its docstring.

## Why the cantilever does not use `step()`

It cannot reach a static equilibrium in reasonable time. Measured: 4,000 steps
at `dt=0.05` reached 54% of the converged deflection and was still creeping,
because the solver's Jacobian drops `dR/dF` and bending is rotation-dominated.
A divergence was also recorded at `dt=0.5` with `cg_iters=400` on a clean
480-element beam, but it does **not** reproduce against the delivered module:
re-run, that configuration creeps monotonically to a tip deflection of 0.011065,
which agrees with the static solve to three significant figures. The original
run was made against the earlier frozen implementation, so do not quote the
divergence as current behaviour. The test therefore solves the true nonlinear
equilibrium in float64 with `K` used only as a preconditioner.

Float64 is also required, not a convenience: at equilibrium the nodal elastic
terms are ~600x the nodal weight they must cancel to, so float32 noise exceeds
the load being balanced. The float64 reference is validated against the GPU
kernel to float32 roundoff in `test_patch_test.py`, which is what licenses
using it.
