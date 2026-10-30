"""
The patch test: a mesh under a uniform (affine) deformation.

Linear tetrahedra have a constant deformation gradient, so an affine
displacement field is something the element type represents EXACTLY, with no
discretisation error. That makes this a verification test rather than an
accuracy test: a failure is an assembly bug, not an approximation.

Three independent properties are checked.

1. F equals the imposed matrix A in every element, whatever the element's
   shape. This is a property of the geometry and of B = Dm^-1.
2. Every INTERIOR node carries zero net internal force. Since P is then the
   same constant matrix everywhere, the discrete internal force at a node is
   -P times the integral of the shape-function gradient over its support,
   and that integral vanishes for a node whose support does not touch the
   boundary. Exactly zero, to roundoff. This is the real assembly test: it
   exercises W, B, the stress, and the scatter to the four nodes.
3. The GPU kernel agrees with an independently written float64 NumPy
   implementation of the same model, node by node.

The patch test must pass on ANY mesh, including a badly shaped one, which is
what makes it usable on cut meshes later.
"""
import numpy as np
import pytest

import femkit as fk


E, NU = 1.0e5, 0.3
NX = NY = NZ = 3

# A deliberately non-symmetric affine map: stretch, compression and shear all
# at once, so no component of the stress can be accidentally zero.
A_AFFINE = np.array([[1.020, 0.010, 0.000],
                     [0.000, 0.990, 0.015],
                     [0.005, 0.000, 1.010]])

TOL = 1.0e-3        # as a fraction of the 1%-stretch force; observed ~2.3e-5
TOL_F = 1.0e-6      # absolute, on |F - A|; observed ~1.1e-7 (float32 roundoff)


@pytest.fixture(scope='module')
def patch():
    verts, tets, vid = fk.grid_mesh(NX, NY, NZ)
    sim = fk.make_sim(verts, tets, E, NU)
    mu, _E_eff, _nu_eff = fk.effective_constants(E, NU)
    deformed = fk.apply_affine(verts, A_AFFINE)
    return dict(verts=verts, tets=tets, vid=vid, sim=sim, mu=mu,
                deformed=deformed,
                ref=fk.force_scale(sim, verts, strain=0.01),
                inter=fk.interior_nodes(NX, NY, NZ, vid))


def test_deformation_gradient_is_exactly_the_imposed_matrix(patch):
    """Linear tets reproduce an affine field exactly, on every element."""
    verts, tets, x = patch['verts'], patch['tets'], patch['deformed']
    worst = 0.0
    for c in tets:
        i0, i1, i2, i3 = (int(q) for q in c)
        Dm = np.column_stack([verts[i0] - verts[i3],
                              verts[i1] - verts[i3],
                              verts[i2] - verts[i3]]).astype(np.float64)
        Ds = np.column_stack([x[i0] - x[i3],
                              x[i1] - x[i3],
                              x[i2] - x[i3]]).astype(np.float64)
        F = Ds @ np.linalg.inv(Dm)
        worst = max(worst, float(np.abs(F - A_AFFINE).max()))
    assert worst < TOL_F, 'max |F - A| over %d elements = %.4g' % (len(tets), worst)


def test_interior_nodes_carry_no_net_force(patch):
    """
    The core assembly check. Under uniform stress the internal force must
    vanish at every node whose support is interior.
    """
    f = fk.elastic_forces(patch['sim'], patch['deformed'])
    inter = patch['inter']
    assert len(inter) > 0, 'grid too coarse to have interior nodes'
    worst = float(np.abs(f[inter]).max())
    assert worst / patch['ref'] < TOL, (
        'interior node force %.4g is %.3g of the 1%%-stretch force'
        % (worst, worst / patch['ref']))


def test_boundary_nodes_do_carry_force(patch):
    """
    Guards against the previous test passing trivially. If the force kernel
    returned zeros everywhere, the interior check would pass and mean nothing;
    the boundary must carry the applied traction.
    """
    f = fk.elastic_forces(patch['sim'], patch['deformed'])
    assert float(np.abs(f).max()) > 0.1 * patch['ref'], (
        'no boundary traction: the force kernel may be returning zeros')


def test_gpu_kernel_matches_an_independent_numpy_implementation(patch):
    """
    The Taichi kernel against float64 NumPy, written separately from the same
    equations. Agreement to float32 roundoff means both implement the same
    model, which is what licenses using the NumPy version as a reference in
    the cantilever test, where float32 cannot resolve equilibrium.
    """
    f_gpu = fk.elastic_forces(patch['sim'], patch['deformed'])
    f_ref = fk.reference_forces(patch['verts'], patch['tets'],
                                patch['deformed'], patch['mu'])
    worst = float(np.abs(f_gpu - f_ref).max())
    assert worst / patch['ref'] < TOL, (
        'GPU vs NumPy: max node difference %.4g = %.3g of reference'
        % (worst, worst / patch['ref']))


def test_vectorised_reference_matches_the_loop_reference(patch):
    """
    The batched float64 reference used by the static solves must agree with the
    straightforward per-element loop. Pure float64 on both sides, so this is a
    tight check.
    """
    a = fk.reference_forces(patch['verts'], patch['tets'],
                            patch['deformed'], patch['mu'])
    b = fk.reference_forces_vec(patch['verts'], patch['tets'],
                                patch['deformed'], patch['mu'])
    assert np.abs(a - b).max() < 1.0e-9 * max(1.0, float(np.abs(a).max()))


def test_force_evaluation_is_nearly_deterministic(patch):
    """
    `_get_force` scatters with atomic adds, whose summation order is not fixed,
    so repeated evaluations of the SAME input need not agree bit for bit. This
    measures that spread rather than assuming it away.

    Observed on this mesh: about 2e-7 of the 1%-stretch force. Small, but it is
    the reason run-to-run differences exist at all, and the bound here is loose
    enough to tolerate a different GPU while still catching a real regression.
    """
    runs = [fk.elastic_forces(patch['sim'], patch['deformed']) for _ in range(20)]
    spread = max(float(np.abs(r - runs[0]).max()) for r in runs)
    assert spread / patch['ref'] < 1.0e-4, (
        'non-determinism %.4g = %.3g of reference' % (spread, spread / patch['ref']))
