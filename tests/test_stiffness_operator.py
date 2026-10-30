"""
Algebraic properties of the force Jacobian K that the implicit solver uses.

`_matmul` applies A = M - dt^2 K matrix-free, and CG is only a valid solver if
A is symmetric positive definite. Two of the tests here establish that it is.
The third establishes, quantitatively, that K is NOT the true tangent of the
corotational force, because `dP = 2 mu dF` treats the rotation R as constant
and therefore drops dR/dF.

That omission is the standard "linear stiffness" corotational approximation and
it does not affect WHERE the simulation comes to rest, since the equilibrium is
determined by the force, not by the Jacobian. It does affect how quickly it gets
there, and it is severe exactly for rotation-dominated deformation such as
bending, which is why the cantilever creeps instead of settling.
"""
import numpy as np
import pytest

import femkit as fk

pytest.importorskip('scipy', reason='stiffness assembly needs SciPy')

E, NU = 1.0e5, 0.3


@pytest.fixture(scope='module')
def beam():
    verts, tets, vid = fk.grid_mesh(10, 1, 1, size=(1.0, 0.1, 0.1))
    fixed = np.zeros(len(verts), dtype=np.int32)
    for k in range(2):
        for j in range(2):
            fixed[vid(0, j, k)] = 1
    mu, _, _ = fk.effective_constants(E, NU)
    return dict(verts=verts, tets=tets, vid=vid, fixed=fixed, mu=mu,
                J=fk.assemble_stiffness(verts, tets, mu))


def test_stiffness_is_symmetric(beam):
    """
    Required by CG. It also follows from the force being conservative: K is a
    Hessian of elastic energy. Observed asymmetry is at machine epsilon.
    """
    J = beam['J']
    rel = float(abs(J - J.T).max() / abs(J).max())
    assert rel < 1.0e-12, 'relative asymmetry %.3g' % rel


def test_stiffness_is_positive_definite_on_the_free_dofs(beam):
    """
    -K must be positive definite once rigid modes are removed by the clamp,
    which makes A = M - dt^2 K symmetric positive definite for every dt.

    This matters for the open CG breakdown: the operator is SPD by
    construction, so an indefinite `p^T A p` cannot come from the model itself.
    It must come from non-finite B or W (a degenerate element) or from float32
    loss of orthogonality. That narrows the search considerably.
    """
    free = np.flatnonzero(np.repeat(beam['fixed'] == 0, 3))
    Kff = (-beam['J'])[free][:, free].toarray()
    ev = np.linalg.eigvalsh(0.5 * (Kff + Kff.T))
    assert ev.min() > 0.0, 'smallest eigenvalue %.4g: operator is indefinite' % ev.min()


def test_jacobian_omits_the_rotation_derivative(beam):
    """
    Quantifies the approximation, by feeding K a displacement field that is a
    pure infinitesimal rigid rotation.

    The true force response to a rigid rotation is zero: that is exactly what
    `test_rigid_invariance` measures. A correct tangent would therefore return
    (close to) zero here. K instead returns a response comparable to the one it
    gives for a genuine stretch of the same magnitude, which is the signature of
    the missing dR/dF term.

    This test asserts the DEFECT, because the defect is real and documented. If
    someone later adds the rotation derivative, this test should fail and be
    rewritten -- that is the intended behaviour, not a nuisance.
    """
    verts, J = beam['verts'], beam['J']
    free = np.flatnonzero(np.repeat(beam['fixed'] == 0, 3))
    n = len(verts)
    theta = 1.0e-3

    Q = fk.rotation_matrix((0, 1, 0), theta)
    u_rot = (fk.apply_affine(verts, Q).astype(np.float64)
             - verts.astype(np.float64)).reshape(-1)
    u_str = (fk.apply_affine(verts, np.diag([1.0 + theta, 1.0, 1.0])).astype(np.float64)
             - verts.astype(np.float64)).reshape(-1)
    # Compare at equal displacement magnitude, so the ratio is about the
    # operator and not about how big the two fields happen to be.
    u_rot = u_rot / np.linalg.norm(u_rot[free])
    u_str = u_str / np.linalg.norm(u_str[free])

    r_rot = float(np.linalg.norm((J @ u_rot)[free]))
    r_str = float(np.linalg.norm((J @ u_str)[free]))

    # The true (force-based) response to the same rigid rotation, for contrast.
    sim = fk.make_sim(verts, beam['tets'], E, NU)
    ref = fk.force_scale(sim, verts, strain=0.01)
    true_rot = float(np.abs(fk.elastic_forces(sim, fk.apply_affine(verts, Q))).max())

    assert true_rot / ref < 1.0e-3, 'sanity: the force model is rotation invariant'
    assert r_rot > 0.05 * r_str, (
        'expected K to respond spuriously to rigid rotation (the dropped dR/dF '
        'term); got |K u_rot| = %.4g against |K u_stretch| = %.4g' % (r_rot, r_str))
