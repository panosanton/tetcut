"""Validate the inverted-element stress path against the f64 reference.

Two things must hold before this is worth running interactively:

  1. EQUIVALENCE. While no element is inverted, invertible=True must produce
     the same forces as the default polar path. If it does not, the flag
     changes ordinary simulation, which it must not.

  2. CORRECTION. Once elements are inverted, the two must DISAGREE, and the
     new path must be the one whose force pulls the element back out. The
     polar path reports an inverted element as mildly stretched, because its
     R is a reflection, so its force drives the inversion deeper.

Run:  python tools/probe_invertible.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tests'))
import femkit as fk  # noqa: E402

E, NU = 3.5714e4, 0.45


def forces(verts, tets, deformed, volumetric, invertible):
    sim = fk.make_sim(verts, tets, young_modulus=E, poisson_ratio=NU,
                      volumetric=volumetric, invertible=invertible)
    return fk.elastic_forces(sim, deformed).astype(np.float64)


def squash_along_z(rest, factor):
    """factor > 0 compresses; factor < 0 turns the mesh inside out."""
    return fk.apply_affine(rest, np.diag([1.0, 1.0, factor]))


def main():
    verts, tets, _ = fk.grid_mesh(4, 2, 2, size=(1.0, 0.4, 0.4))
    rest = verts.astype(np.float64)

    print('mesh %d verts / %d tets,  E = %.4g,  nu = %.2f, volumetric on\n'
          % (len(verts), len(tets), E, NU))
    print('%-26s %9s %5s %13s %13s %13s'
          % ('configuration', 'det(F)', 'inv', 'polar |f|max',
             'svd |f|max', 'max |diff|'))
    print('-' * 86)

    for label, factor in (('rest', 1.0),
                          ('mild squash', 0.7),
                          ('heavy squash', 0.2),
                          ('flattened', 0.02),
                          ('INVERTED -0.3', -0.3),
                          ('INVERTED -1.0', -1.0)):
        x = squash_along_z(rest, factor)
        f_polar = forces(verts, tets, x, True, False)
        f_svd = forces(verts, tets, x, True, True)
        # Print the NUMBER, not a verdict. The first version of this probe
        # reported a boolean and a max-magnitude, both of which happened to
        # match while the fields themselves differed, which read as "the flag
        # does nothing" when the flag was working.
        print('%-26s %9.3f %5s %13.4g %13.4g %13.4g'
              % (label, factor, 'yes' if factor < 0 else 'no',
                 np.abs(f_polar).max(), np.abs(f_svd).max(),
                 np.abs(f_polar - f_svd).max()))

    # Does the force actually push an inverted element back out? Take the
    # most-inverted configuration and ask whether the net force on the moved
    # vertices has a positive z component, i.e. back toward un-inverted.
    print('\nrestoring direction on an inverted mesh (z should be POSITIVE,'
          '\npushing the flipped layer back through to where it belongs):')
    x = squash_along_z(rest, -0.5)
    moved = np.flatnonzero(rest[:, 2] > 1e-6)
    for name, inv in (('polar (default)', False), ('svd (invertible)', True)):
        f = forces(verts, tets, x, True, inv)
        print('   %-20s sum f_z on the flipped layer = %+.4g'
              % (name, f[moved, 2].sum()))


if __name__ == '__main__':
    main()
