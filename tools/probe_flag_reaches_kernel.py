"""Does ti.static(self._invertible) actually recompile per instance?

probe_invertible.py found the two stress paths producing IDENTICAL forces even
on an inverted mesh, where the algebra says they must differ by a sign. Either
the flag is not reaching the kernel or the kernel is not being recompiled for
the second instance. This separates those.

Relevant: this project runs ti.init(..., offline_cache=True).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tests'))
import femkit as fk  # noqa: E402

E, NU = 3.5714e4, 0.45

verts, tets, _ = fk.grid_mesh(2, 1, 1, size=(1.0, 0.4, 0.4))
rest = verts.astype(np.float64)
inverted = fk.apply_affine(rest, np.diag([1.0, 1.0, -0.5]))

print('order: default first, then invertible')
a = fk.make_sim(verts, tets, young_modulus=E, poisson_ratio=NU,
                volumetric=True, invertible=False)
b = fk.make_sim(verts, tets, young_modulus=E, poisson_ratio=NU,
                volumetric=True, invertible=True)
print('   a._invertible = %s   b._invertible = %s' % (a._invertible,
                                                      b._invertible))
fa = fk.elastic_forces(a, inverted)
fb = fk.elastic_forces(b, inverted)
print('   |f|max  default %.6g   invertible %.6g   identical %s'
      % (np.abs(fa).max(), np.abs(fb).max(), np.allclose(fa, fb)))

print('order REVERSED: invertible first, then default')
c = fk.make_sim(verts, tets, young_modulus=E, poisson_ratio=NU,
                volumetric=True, invertible=True)
d = fk.make_sim(verts, tets, young_modulus=E, poisson_ratio=NU,
                volumetric=True, invertible=False)
fc = fk.elastic_forces(c, inverted)
fd = fk.elastic_forces(d, inverted)
print('   |f|max  invertible %.6g   default %.6g   identical %s'
      % (np.abs(fc).max(), np.abs(fd).max(), np.allclose(fc, fd)))

print()
if np.allclose(fa, fb) and np.allclose(fc, fd) and np.allclose(fa, fc):
    print('All four identical, and the order did not matter: the FIRST')
    print('compiled variant is being reused for every instance. The flag is')
    print('set correctly on the object but ti.static captured it once.')
elif np.allclose(fa, fc):
    print('Order did not change the first result but the pairs differ:')
    print('recompilation works and something else is wrong.')
else:
    print('Order CHANGED the result: whichever variant compiles first wins,')
    print('which is the kernel cache, not the flag.')
