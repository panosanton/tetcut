"""Is Taichi's polar_decompose already inversion-aware?

My whole diagnosis assumed `ti.polar_decompose` returns a REFLECTION when
det(F) < 0, as the textbook polar decomposition does, which would make the
corotational force drive an inversion deeper. I modelled that in numpy using
numpy's SVD and got a clear sign flip.

But the two force paths measure identical on inverted meshes, so that premise
is suspect. Taichi's svd was already seen to return proper rotations with the
sign absorbed into the smallest singular value. If polar_decompose is built on
that svd, then its R is a genuine ROTATION even when det(F) < 0, the existing
code was never broken in the way I claimed, and the real cause of the
oscillation is still unidentified.

Decisive test: det(R) on an inverted F. -1 means reflection, +1 means rotation.
"""
import numpy as np
import taichi as ti

ti.init(arch=ti.cpu)

res = ti.field(ti.f32, shape=(3, 3, 3))


@ti.kernel
def probe(a22: ti.f32):
    F = ti.Matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, a22]])
    R, S = ti.polar_decompose(F)
    for i, j in ti.static(ti.ndrange(3, 3)):
        res[0, i, j] = R[i, j]
        res[1, i, j] = S[i, j]
        res[2, i, j] = (R @ S)[i, j]


print('%10s %10s %10s %12s %14s'
      % ('F[2,2]', 'det(F)', 'det(R)', 'R is a', 'R@S == F'))
print('-' * 62)
for a22 in (1.0, 0.5, 0.02, -0.5, -1.0, -2.0):
    probe(a22)
    a = res.to_numpy()
    R, S, RS = a[0], a[1], a[2]
    dR = float(np.linalg.det(R))
    print('%10.2f %10.2f %10.3f %12s %14s'
          % (a22, a22, dR, 'rotation' if dR > 0 else 'REFLECTION',
             np.allclose(RS, np.diag([1.0, 1.0, a22]), atol=1e-5)))

print()
print('numpy, for contrast -- the textbook polar decomposition:')
for a22 in (-0.5, -2.0):
    F = np.diag([1.0, 1.0, a22])
    U, s, Vt = np.linalg.svd(F)
    R = U @ Vt
    print('   F[2,2]=%+.2f  det(R)=%+.3f  %s'
          % (a22, np.linalg.det(R),
             'rotation' if np.linalg.det(R) > 0 else 'REFLECTION'))
