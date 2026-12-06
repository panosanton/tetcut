"""
Shared helpers for the FEM verification tests.

Three groups of things live here:

1. Mesh builders. Kuhn's six-tetrahedron decomposition of a hexahedral grid,
   which tiles space conformingly (every cell uses the same pattern, so the
   diagonal chosen on a shared cell face agrees from both sides). Gives a
   well-shaped, analytically-known mesh with an exactly-known interior, which
   is what the patch test needs.

2. A driver that computes nodal elastic forces for a prescribed deformation,
   bypassing the time integrator entirely. The verification tests are about
   the force model, not about the solve.

3. An independent NumPy reimplementation of the same force model, used to
   check the Taichi kernel against something that was written separately.
   It mirrors `_FEMSimulator._get_force` term for term, including the
   `abs(det)` convention for rest volume.

IMPORTANT, and the reason several tests look the way they do: with no flag
passed to `make_sim` below, the material model built here is

    P = 2 * mu * (F - R)

with no volumetric term, so the material behaves as if lambda = 0 and the
EFFECTIVE constants are

    nu_eff = 0                 (regardless of the poisson_ratio argument)
    E_eff  = 2 * mu = E / (1 + nu)

The volumetric term exists behind `volumetric=True`, which realises the
requested (E, nu), and **the production default enables it**. It is off by
default in THIS HARNESS only, because the project's earlier results were
measured without it and several tests document that operator specifically.
Linear tetrahedra also lock as nu approaches 0.5, which is a cost of the term
rather than a reason it is disabled; `test_cantilever.py` measures it.
Either way, any comparison against an analytical elasticity solution must use
the effective constants, not the nominal arguments. See `effective_constants`,
and `_FEMSimulator.effective_constants()` for the same thing from a live
simulator.
"""
import numpy as np

from tetcut.fem.simulator import _FEMSimulator


# ----------------------------------------------------------------------
# Material
# ----------------------------------------------------------------------

def effective_constants(young_modulus: float, poisson_ratio: float,
                        volumetric: bool = False):
    """
    The constants the implemented model actually realises.

    Returns (mu, E_eff, nu_eff). With the volumetric (lambda) term absent,
    which is this function's default and matches
    `_FEMSimulator(volumetric=False)` rather than that class's own default of
    True, small-strain behaviour is that of an isotropic solid with nu = 0 and
    Young's modulus 2*mu. With it enabled the requested constants are
    realised.
    """
    mu = young_modulus / (2.0 * (1.0 + poisson_ratio))
    if not volumetric:
        return mu, 2.0 * mu, 0.0
    la = (young_modulus * poisson_ratio
          / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio)))
    return mu, mu * (3.0 * la + 2.0 * mu) / (la + mu), la / (2.0 * (la + mu))


def lame_lambda(young_modulus: float, poisson_ratio: float) -> float:
    return (young_modulus * poisson_ratio
            / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio)))


# ----------------------------------------------------------------------
# Mesh builders
# ----------------------------------------------------------------------

# Kuhn's triangulation: the six tetrahedra are the six orderings in which a
# monotone path can walk from corner 000 to corner 111 along cube edges.
# Local corner index is (di + 2*dj + 4*dk).
_KUHN = (
    (0, 1, 3, 7),
    (0, 1, 5, 7),
    (0, 2, 3, 7),
    (0, 2, 6, 7),
    (0, 4, 5, 7),
    (0, 4, 6, 7),
)


def grid_mesh(nx: int, ny: int, nz: int, size=(1.0, 1.0, 1.0)):
    """
    Hexahedral grid of nx*ny*nz cells over a box of the given size, each cell
    split into six tetrahedra.

    Returns (verts (N,3) float32, tets (M,4) int32, index) where `index` maps
    (i, j, k) node coordinates to a vertex id, so tests can select boundary and
    interior nodes exactly rather than by geometric tolerance.
    """
    sx, sy, sz = size
    xs = np.linspace(0.0, sx, nx + 1)
    ys = np.linspace(0.0, sy, ny + 1)
    zs = np.linspace(0.0, sz, nz + 1)

    def vid(i, j, k):
        return (k * (ny + 1) + j) * (nx + 1) + i

    verts = np.empty(((nx + 1) * (ny + 1) * (nz + 1), 3), dtype=np.float32)
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                verts[vid(i, j, k)] = (xs[i], ys[j], zs[k])

    tets = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                corner = [
                    vid(i + (b & 1), j + ((b >> 1) & 1), k + ((b >> 2) & 1))
                    for b in range(8)
                ]
                for p in _KUHN:
                    tets.append([corner[p[0]], corner[p[1]],
                                 corner[p[2]], corner[p[3]]])

    return verts, np.asarray(tets, dtype=np.int32), vid


def interior_nodes(nx: int, ny: int, nz: int, vid):
    """
    Node ids strictly inside the grid, i.e. whose shape-function support does
    not touch the box boundary. These are the nodes the patch test requires to
    carry exactly zero net internal force under a uniform deformation.
    """
    out = []
    for k in range(1, nz):
        for j in range(1, ny):
            for i in range(1, nx):
                out.append(vid(i, j, k))
    return np.asarray(out, dtype=np.int64)


def single_tet():
    """One well-shaped tetrahedron, as the minimal case."""
    verts = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    tets = np.array([[0, 1, 2, 3]], dtype=np.int32)
    return verts, tets


def sliver_tet(aspect: float):
    """
    A tetrahedron whose shape degenerates as `aspect` grows: three vertices form
    a unit triangle, the fourth is pushed toward that triangle's plane. Height
    is 1/aspect, so rest volume falls like 1/aspect while edge lengths stay
    order 1. This is the needle/sliver geometry the cutting pipeline produces.
    """
    h = 1.0 / float(aspect)
    verts = np.array([
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.5, 0.8660254, 0.0],
        [0.5, 0.2886751, h],
    ], dtype=np.float32)
    tets = np.array([[0, 1, 2, 3]], dtype=np.int32)
    return verts, tets


# ----------------------------------------------------------------------
# Rigid transforms and affine deformations
# ----------------------------------------------------------------------

def rotation_matrix(axis, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation about `axis` (need not be normalised)."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0.0, -a[2], a[1]],
                  [a[2], 0.0, -a[0]],
                  [-a[1], a[0], 0.0]])
    return (np.eye(3) + np.sin(angle_rad) * K
            + (1.0 - np.cos(angle_rad)) * (K @ K))


def apply_affine(verts: np.ndarray, A, b=(0.0, 0.0, 0.0)) -> np.ndarray:
    """x = A X + b, in float64 then cast once, so the mesh itself is not the
    source of error under test."""
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return (verts.astype(np.float64) @ A.T + b).astype(np.float32)


def polar_rotation(F: np.ndarray) -> np.ndarray:
    """
    Rotation factor of the polar decomposition F = R S, matching what
    `ti.polar_decompose` returns for an orientation-preserving F.
    """
    U, _s, Vt = np.linalg.svd(np.asarray(F, dtype=np.float64))
    return U @ Vt


# ----------------------------------------------------------------------
# Driving the simulator
# ----------------------------------------------------------------------

def make_sim(verts, tets, young_modulus=1.0e5, poisson_ratio=0.3,
             density=1000.0, fixed=None, gravity=(0.0, 0.0, 0.0),
             volumetric=False, corotational_tangent=False, tangent_psd=True,
             adaptive_substeps=0, osc_threshold=8):
    """
    Build a simulator with capacity equal to the mesh (nothing here cuts, so
    the usual 4x headroom would only waste memory across a parametrised run).

    `corotational_tangent` and `volumetric` both default to False here while
    the production defaults are True. That is deliberate, not drift: several tests exist to document
    the properties of the rest-shape tangent (its 13 per cent error at rest,
    its spurious response to a rigid rotation, the cantilever creep that
    follows), and those measurements are about that operator specifically.
    Tests about the shipped tangent pass True explicitly -- see
    test_tangent_psd_projection.py. The same holds for `volumetric`: the
    material tests assert that the Poisson ratio is inert without the lambda
    term and realised with it, so each passes the flag it is about.
    """
    n = len(verts)
    if fixed is None:
        fixed = np.zeros(n, dtype=np.int32)
    return _FEMSimulator(
        vertices=np.ascontiguousarray(verts, dtype=np.float32),
        tetrahedra=np.ascontiguousarray(tets, dtype=np.int32),
        fixed_mask=np.ascontiguousarray(fixed, dtype=np.int32),
        young_modulus=young_modulus,
        poisson_ratio=poisson_ratio,
        density=density,
        gravity=np.asarray(gravity, dtype=np.float32),
        volumetric=volumetric,
        corotational_tangent=corotational_tangent,
        tangent_psd=tangent_psd,
        adaptive_substeps=adaptive_substeps,
        osc_threshold=osc_threshold,
        capacity_verts=n + 1,
        capacity_tets=len(tets) + 1,
    )


def elastic_forces(sim, deformed: np.ndarray) -> np.ndarray:
    """
    Nodal elastic forces for a prescribed deformed configuration, with gravity
    explicitly zeroed.

    Writes positions, clears the force accumulator and calls the force kernel
    directly. The time integrator, the CG solve and the cutting springs are all
    bypassed: these tests are about the force model.
    """
    n = sim.n_verts
    idx = np.arange(n, dtype=np.int32)
    sim.write_vert_state(
        idx,
        np.ascontiguousarray(deformed, dtype=np.float32),
        np.zeros((n, 3), dtype=np.float32),
    )
    sim._clear_forces(n)
    sim._get_force(np.zeros(3, dtype=np.float32), n, sim.n_tets)
    return sim._forces.to_numpy()[:n].astype(np.float64)


def reference_forces(rest, tets, deformed, mu: float, lam: float = 0.0) -> np.ndarray:
    """
    Independent NumPy implementation of `_get_force`'s elastic term, in float64.

    Mirrors the kernel term for term: rest volume uses abs(det)/6 (so tet
    orientation does not matter), B = Dm^-1, F = Ds B, P = 2 mu (F - R) with R
    the polar factor, H = -W P B^T, and node i<3 receives column i of H while
    node 3 receives the negated sum.
    """
    rest = np.asarray(rest, dtype=np.float64)
    deformed = np.asarray(deformed, dtype=np.float64)
    f = np.zeros_like(rest)
    for c in tets:
        i0, i1, i2, i3 = int(c[0]), int(c[1]), int(c[2]), int(c[3])
        Dm = np.column_stack([rest[i0] - rest[i3],
                              rest[i1] - rest[i3],
                              rest[i2] - rest[i3]])
        W = abs(np.linalg.det(Dm)) / 6.0
        B = np.linalg.inv(Dm)
        Ds = np.column_stack([deformed[i0] - deformed[i3],
                              deformed[i1] - deformed[i3],
                              deformed[i2] - deformed[i3]])
        F = Ds @ B
        R = polar_rotation(F)
        P = 2.0 * mu * (F - R)
        if lam:
            P = P + lam * (np.trace(R.T @ F) - 3.0) * R
        H = -W * P @ B.T
        for col, node in enumerate((i0, i1, i2)):
            f[node] += H[:, col]
            f[i3] -= H[:, col]
    return f


def reference_forces_vec(rest, tets, deformed, mu: float, lam: float = 0.0) -> np.ndarray:
    """
    Vectorised float64 twin of `reference_forces`, for the cases that need many
    force evaluations (the static solves). Identical algebra, batched over
    elements with NumPy's stacked linear algebra.

    Used in place of the GPU kernel wherever the quantity under test is the
    MODEL rather than the arithmetic: see `test_cantilever`, where float32
    cannot resolve static equilibrium at all.
    """
    rest = np.asarray(rest, dtype=np.float64)
    deformed = np.asarray(deformed, dtype=np.float64)
    i0, i1, i2, i3 = (tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 3])
    Dm = np.stack([rest[i0] - rest[i3],
                   rest[i1] - rest[i3],
                   rest[i2] - rest[i3]], axis=2)
    W = np.abs(np.linalg.det(Dm)) / 6.0
    B = np.linalg.inv(Dm)
    Ds = np.stack([deformed[i0] - deformed[i3],
                   deformed[i1] - deformed[i3],
                   deformed[i2] - deformed[i3]], axis=2)
    F = Ds @ B
    U, _s, Vt = np.linalg.svd(F)
    R = U @ Vt
    P = 2.0 * mu * (F - R)
    if lam:
        tr = np.trace(np.swapaxes(R, 1, 2) @ F, axis1=1, axis2=2) - 3.0
        P = P + lam * tr[:, None, None] * R
    H = -W[:, None, None] * (P @ np.swapaxes(B, 1, 2))
    f = np.zeros_like(rest)
    for col, node in enumerate((i0, i1, i2)):
        np.add.at(f, node, H[:, :, col])
        np.add.at(f, i3, -H[:, :, col])
    return f


# The twelve nodal perturbation patterns, matching `_matmul`: perturbing node u
# (0..2) in component d changes column u of Ds; perturbing the apex node 3
# changes every column by -1 in component d.
def _perturbations():
    out = []
    for u in range(4):
        for d in range(3):
            dD = np.zeros((3, 3))
            if u == 3:
                dD[d, :] = -1.0
            else:
                dD[d, u] = 1.0
            out.append((u, d, dD))
    return out


_PERTURB = _perturbations()


def assemble_stiffness(rest, tets, mu: float, lam: float = 0.0):
    """
    Assemble the force Jacobian the simulator itself uses, as a sparse matrix.

    This mirrors `_matmul`'s per-element algebra exactly, including its central
    approximation: `dP = 2 mu dF`, which treats the rotation R as constant and
    so DROPS dR/dF. The result is therefore NOT the true tangent of the
    corotational force; it is the small-rotation (linear elasticity) stiffness.
    Returns J = d(force)/d(position) in node-major DOF order, so -J is the
    positive-definite stiffness.

    Needs SciPy, which the rest of this module does not.
    """
    import scipy.sparse as sp

    rest = np.asarray(rest, dtype=np.float64)
    n = len(rest)
    i0, i1, i2, i3 = (tets[:, 0], tets[:, 1], tets[:, 2], tets[:, 3])
    Dm = np.stack([rest[i0] - rest[i3],
                   rest[i1] - rest[i3],
                   rest[i2] - rest[i3]], axis=2)
    W = np.abs(np.linalg.det(Dm)) / 6.0
    B = np.linalg.inv(Dm)
    Bt = np.swapaxes(B, 1, 2)
    nodes = (i0, i1, i2, i3)

    eye = np.eye(3)
    rows, cols, vals = [], [], []
    for (u, d, dD) in _PERTURB:
        dF = dD @ B                                                 # (M,3,3)
        dP = (2.0 * mu) * dF
        if lam:
            dP = dP + lam * np.trace(dF, axis1=1, axis2=2)[:, None, None] * eye
        dH = -W[:, None, None] * dP @ Bt                            # (M,3,3)
        contrib = [dH[:, :, 0], dH[:, :, 1], dH[:, :, 2]]
        contrib.append(-(dH[:, :, 0] + dH[:, :, 1] + dH[:, :, 2]))
        src = 3 * nodes[u] + d                                      # perturbed DOF
        for a in range(4):
            for j in range(3):
                rows.append(3 * nodes[a] + j)
                cols.append(src)
                vals.append(contrib[a][:, j])
    return sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(3 * n, 3 * n)).tocsr()


def static_solve(rest, tets, mu: float, fext, fixed,
                 tol=1.0e-10, max_iter=5000, lam: float = 0.0):
    """
    True nonlinear static equilibrium of the corotational force model, in
    float64: find x with f_elastic(x) + fext = 0 at the free nodes.

    Quasi-Newton, using -J (above) as a fixed preconditioner. Because -J
    overestimates stiffness for rotation-dominated deformation, the step is
    conservative, so the iteration is stable and monotone rather than fast.
    Convergence is certified by the relative L2 force residual, which is
    mesh-independent, not by the size of the step.

    Returns (positions, iterations, relative_residual).
    """
    import scipy.sparse.linalg as spla

    rest = np.asarray(rest, dtype=np.float64)
    n = len(rest)
    free = np.flatnonzero(np.repeat(np.asarray(fixed) == 0, 3))
    fext = np.asarray(fext, dtype=np.float64).reshape(-1)
    scale = np.linalg.norm(fext[free])
    lu = spla.splu((-assemble_stiffness(rest, tets, mu, lam))[free][:, free].tocsc())

    pos = rest.copy()
    resid = np.inf
    it = 0
    for it in range(1, max_iter + 1):
        r = (reference_forces_vec(rest, tets, pos, mu, lam).reshape(-1) + fext)[free]
        resid = float(np.linalg.norm(r) / scale)
        if resid < tol:
            break
        step = np.zeros(3 * n)
        step[free] = lu.solve(r)
        pos += step.reshape(n, 3)
    return pos, it, resid


def force_scale(sim, rest: np.ndarray, strain: float = 0.01) -> float:
    """
    A physically meaningful reference magnitude: the largest nodal force the
    same mesh produces under a uniform `strain` stretch along x.

    Absolute force tolerances are meaningless here, since they depend on mu, on
    mesh size and on element volume. Expressing a spurious force as a fraction
    of the force from a 1% stretch is scale-free and says something a reader can
    interpret.
    """
    stretched = apply_affine(rest, np.diag([1.0 + strain, 1.0, 1.0]))
    return float(np.abs(elastic_forces(sim, stretched)).max())


def settle(sim, dt=0.01, damping=20.0, v_max=1.0e9, cg_iters=200,
           chunk=200, max_chunks=200, tol=1.0e-9):
    """
    Run the integrator until the mesh stops moving, and return
    (positions, n_steps, max_speed, last_shift).

    Used by the cantilever test. The static equilibrium reached is a property of
    the force model alone, not of the Jacobian approximation: the step solves
    (M - dt^2 K) v = M v_old + dt f, so a state with v = 0 is a fixed point
    exactly when the total nodal force f vanishes. The approximate K changes how
    fast we get there, not where.
    """
    n = sim.n_verts
    prev = sim.positions.to_numpy()[:n].copy()
    steps = 0
    shift = np.inf
    for _ in range(max_chunks):
        for _ in range(chunk):
            sim.step(dt, damping, v_max, cg_iters)
        steps += chunk
        cur = sim.positions.to_numpy()[:n]
        shift = float(np.abs(cur - prev).max())
        prev = cur.copy()
        if shift < tol:
            break
    speed = float(np.linalg.norm(
        sim.velocities.to_numpy()[:n], axis=1).max())
    return prev, steps, speed, shift
