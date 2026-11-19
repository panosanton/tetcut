"""Pin down Taichi's svd contract before relying on it in the solver.

Two things need confirming, because the inverted-element fix depends on both:
  1. the factor order and whether it is F = U S V^T,
  2. whether the singular values come back sorted, because the reflection fix
     must negate the SMALLEST one and I cannot assume it is index 2.

Taichi cannot introspect kernels defined on stdin, so this has to be a file.
"""
import numpy as np
import taichi as ti

ti.init(arch=ti.cpu)

out = ti.field(ti.f32, shape=(4, 3, 3))


@ti.kernel
def decompose(a00: ti.f32, a11: ti.f32, a22: ti.f32):
    F = ti.Matrix([[a00, 0.0, 0.0], [0.0, a11, 0.0], [0.0, 0.0, a22]])
    U, sig, V = ti.svd(F)
    for i, j in ti.static(ti.ndrange(3, 3)):
        out[0, i, j] = U[i, j]
        out[1, i, j] = sig[i, j]
        out[2, i, j] = V[i, j]
        out[3, i, j] = (U @ sig @ V.transpose())[i, j]


for diag in ((2.0, 1.0, 0.5), (0.5, 2.0, 1.0), (1.0, 1.0, -0.5)):
    decompose(*diag)
    a = out.to_numpy()
    U, S, V, recon = a[0], a[1], a[2], a[3]
    s = np.array([S[0, 0], S[1, 1], S[2, 2]])
    print('F = diag%-18s' % (str(diag),))
    print('   singular values      %s   sorted descending: %s'
          % (np.array2string(s, precision=4), bool(np.all(np.diff(s) <= 1e-6))))
    print('   det(U) = %+.3f   det(V) = %+.3f' % (np.linalg.det(U),
                                                  np.linalg.det(V)))
    print('   U S V^T reproduces F: %s'
          % np.allclose(recon, np.diag(diag), atol=1e-5))


# The diagonal cases above could be a special path. Repeat with a general
# inverted F: a random matrix with one axis flipped, then rotated, so nothing
# is axis-aligned.
gen = ti.field(ti.f32, shape=(4, 3, 3))


@ti.kernel
def decompose_general(m: ti.types.ndarray(dtype=ti.f32, ndim=2)):
    F = ti.Matrix([[m[i, j] for j in ti.static(range(3))]
                   for i in ti.static(range(3))])
    U, sig, V = ti.svd(F)
    for i, j in ti.static(ti.ndrange(3, 3)):
        gen[0, i, j] = U[i, j]
        gen[1, i, j] = sig[i, j]
        gen[2, i, j] = V[i, j]
        gen[3, i, j] = (U @ sig @ V.transpose())[i, j]


print()
rng = np.random.default_rng(3)
for trial in range(4):
    A = np.eye(3) + 0.4 * rng.standard_normal((3, 3))
    A[:, 2] *= -1.0                      # force an inversion
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    F = (Q @ A).astype(np.float32)       # rotate so nothing is axis aligned
    decompose_general(np.ascontiguousarray(F))
    a = gen.to_numpy()
    U, S, V, recon = a[0], a[1], a[2], a[3]
    s = np.array([S[0, 0], S[1, 1], S[2, 2]])
    print('general det(F)=%+.3f | sing %s | det(U)=%+.2f det(V)=%+.2f | '
          'recon %s | n_negative=%d'
          % (np.linalg.det(F), np.array2string(s, precision=3),
             np.linalg.det(U), np.linalg.det(V),
             np.allclose(recon, F, atol=1e-4), int((s < 0).sum())))
