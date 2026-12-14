"""What does the Poisson ratio actually change on screen, and by how much?

Raised by an interactive observation: in FORCE drag mode, poking the top of
the bunny's body hard enough to push material inside, sweeping
--poisson-ratio from 0 to 0.49 produced no visible difference. That is either
a wiring bug or a wrong expectation, and the two look identical from the
outside, so this measures what the ratio moves and reports the size of each.

The plumbing checks out by inspection (extra_params wins the merge in
simulation_system.py) and the constants are realised by construction: with
the volumetric term on, E_eff = mu(3la+2mu)/(la+mu) is identically the
requested E at every ratio. So the material's UNIAXIAL stiffness does not
change with nu at all. What changes is the bulk modulus, by 50x from nu = 0
to nu = 0.49, and the shear modulus, by 0.67x in the opposite direction.

Three measurements, in increasing order of how closely they match a poke:

  nu_eff      The textbook definition, and the one that cannot be argued
              with: confine a bar between two pinned ends, squeeze it 10 per
              cent, and read the lateral strain at mid-span.
              nu_eff = -(lateral strain)/(axial strain). The existing test
              only checks that lateral traction is nonzero; this checks the
              magnitude, which is where element locking would show up as a
              realised ratio falling short of the requested one.

  bulk/shear  Static force for a uniform compression against a pure shear of
              the same magnitude. No solver. lambda cannot enter a
              volume-preserving deformation, so the second should barely
              move while the first climbs steeply.

  indent      The poke itself: pin the base, grab a patch of the top face,
              and pull it down with the SAME capped damped-spring actuator
              the inspector's force mode uses. Reports the depth achieved
              and the force it took. The actuator is position seeking, so if
              it is not saturating it will drag the patch to the cursor
              whatever the material does, and the material shows up in the
              force and the cursor lag rather than in the shape. That is the
              candidate explanation for seeing nothing.

Bounded on purpose. An earlier version called femkit.settle(), whose
tolerance is 1e-9 and therefore unreachable in float32, so every
configuration ran its full 40,000-step ceiling. Here the step count is fixed
and the residual speed is reported, so a configuration that had not settled
says so instead of costing an hour.

Run:  python tools/probe_poisson_visible.py
      python tools/probe_poisson_visible.py --no-volumetric
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tests'))
import femkit as fk  # noqa: E402

E_MOD = 3.5714e4
NUS = (0.0, 0.3, 0.45, 0.49)
# Axial compression for the nu_eff bar, as a fraction of length. Small on
# purpose: the Poisson ratio is a small-strain quantity, and at 10 per cent a
# simple shear already has tr(S) - 3 = 0.0024, which lambda = 5.9e5 turns into
# a force of 1.4e3 -- so "volume preserving" stops being true of det(F) = 1
# deformations and the measurement stops being about nu.
SQUEEZE = 0.02
DT, DAMPING, VMAX, CG = 0.01, 20.0, 1.0e9, 50
STEPS = 1500
# The inspector's force-mode gains, so the poke here is the same actuator.
K_ACCEL, A_MAX = 200.0, 500.0


def _load(sim, x):
    pad = np.zeros((sim._capacity_verts - len(x), 3))
    sim.positions.from_numpy(
        np.ascontiguousarray(np.vstack([x, pad]), dtype=np.float32))


def _run(sim, steps=STEPS):
    for _ in range(steps):
        sim.step(DT, DAMPING, VMAX, CG)
    n = sim.n_verts
    v = sim.velocities.to_numpy()[:n]
    return (sim.positions.to_numpy()[:n].astype(np.float64),
            float(np.abs(v).max()))


def nu_from_stress(verts, tets, nu, volumetric, ex=-0.02):
    """The clean measurement of the realised Poisson ratio.

    Not a boundary-value problem at all, which is the point. Two attempts to
    measure this by pinning a bar's ends and squeezing it both returned
    nu_eff above 0.5, which is impossible for an isotropic solid, and neither
    a ten-times-slenderer bar nor a locally measured axial strain moved it.
    The reason is that a pinned end face holds the bar laterally as well --
    the simulator's constraint is per-vertex and cannot pin one axis -- so the
    bar is never in uniaxial stress anywhere, and for a nearly incompressible
    material the pressure field does not decay away from the constraint the
    way Saint-Venant would suggest. That measurement describes a confined
    structure, not the material.

    So apply the definition instead. Uniaxial STRESS means the lateral
    traction vanishes. Impose a homogeneous F = diag(1+ex, 1+et, 1+et), read
    the real GPU forces, and solve for the et that zeroes the net lateral
    force on the y-max face. For a homogeneous deformation of a uniform mesh
    the interior forces vanish (that is the patch test this suite already
    verifies), so the boundary nodes carry exactly the tractions. Then
    nu_eff = -et/ex, with no constraint anywhere and no settling.
    """
    sim = fk.make_sim(verts, tets, young_modulus=E_MOD, poisson_ratio=nu,
                      volumetric=volumetric)
    r = verts.astype(np.float64)
    face = verts[:, 1] > verts[:, 1].max() - 1e-6

    def lateral_force(et):
        f = fk.elastic_forces(
            sim, fk.apply_affine(r, np.diag([1.0 + ex, 1.0 + et, 1.0 + et])))
        return float(f[face, 1].sum())

    # et is a lateral EXPANSION under axial compression, so it runs from 0
    # (nu = 0) to |ex|/2 (nu = 0.5). Bracket slightly wider so an impossible
    # answer shows up as a bracket failure rather than a clamped value.
    lo, hi = -0.25 * abs(ex), 0.75 * abs(ex)
    f_lo, f_hi = lateral_force(lo), lateral_force(hi)
    if f_lo * f_hi > 0.0:
        return float('nan'), float('nan')
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if lateral_force(mid) * f_lo > 0.0:
            lo = mid
        else:
            hi = mid
    et = 0.5 * (lo + hi)
    return -et / ex, lateral_force(et)


def nu_effective(verts, tets, nu, volumetric):
    """Confined compression: pin both end faces, bring them 10 per cent
    closer, and read the lateral strain of the free mid-span."""
    n = len(verts)
    x = verts[:, 0]
    x0, x1 = x.min(), x.max()
    L = x1 - x0
    fixed = (((x < x0 + 1e-6) | (x > x1 - 1e-6))).astype(np.int32)

    sim = fk.make_sim(verts, tets, young_modulus=E_MOD, poisson_ratio=nu,
                      fixed=fixed, volumetric=volumetric)
    start = verts.astype(np.float64).copy()
    start[x > x1 - 1e-6, 0] -= SQUEEZE * L
    _load(sim, start)
    pos, resid = _run(sim)

    # Both strains are measured LOCALLY at mid-span. Dividing the local
    # lateral strain by the COMMANDED global one (-SQUEEZE) is wrong and was
    # the actual error here: both end faces are pinned in all three axes,
    # because the simulator's constraint is per-vertex and cannot pin a
    # single axis, so the ends cannot contract laterally, the bar is stiffer
    # there, and the axial strain redistributes away from uniform. The
    # commanded 2 per cent is then not the strain anywhere in particular.
    # That version reported nu_eff = 0.63 at nu = 0.49, which is impossible
    # for an isotropic solid; going from a 3.3:1 bar at 10 per cent strain to
    # a 10:1 bar at 2 per cent did not move it, which is what ruled
    # barrelling out and pointed at the denominator.
    r = verts.astype(np.float64)
    mid = (np.abs(verts[:, 0] - 0.5 * (x0 + x1)) < 0.06 * L) & (fixed == 0)

    def span(p, ax):
        return p[mid, ax].max() - p[mid, ax].min()

    # Local axial strain, from the separation of two thin slabs either side
    # of mid-span rather than from the boundary displacement.
    lo = np.abs(verts[:, 0] - (0.5 - 0.15) * L - x0) < 0.03 * L
    hi = np.abs(verts[:, 0] - (0.5 + 0.15) * L - x0) < 0.03 * L
    gap0 = r[hi, 0].mean() - r[lo, 0].mean()
    gap1 = pos[hi, 0].mean() - pos[lo, 0].mean()
    axial = (gap1 - gap0) / gap0

    lateral = 0.5 * ((span(pos, 1) - span(r, 1)) / span(r, 1)
                     + (span(pos, 2) - span(r, 2)) / span(r, 2))
    return (-lateral / axial if axial else float('nan')), axial, resid


def bulk_vs_shear(verts, tets, nu, volumetric):
    """Static, no solver: the force model alone."""
    sim = fk.make_sim(verts, tets, young_modulus=E_MOD, poisson_ratio=nu,
                      volumetric=volumetric)
    g = 1.0 - SQUEEZE
    bulk = float(np.abs(fk.elastic_forces(
        sim, fk.apply_affine(verts, np.diag([g, g, g])))).max())
    shear = float(np.abs(fk.elastic_forces(
        sim, fk.apply_affine(verts, np.array([[1.0, SQUEEZE, 0.0],
                                              [0.0, 1.0, 0.0],
                                              [0.0, 0.0, 1.0]])))).max())
    return bulk, shear


def indent(verts, tets, nu, volumetric, depth=0.30, radius=0.18):
    """The poke. Pin the base, grab a patch of the top face, pull it down
    with the inspector's capped damped-spring actuator, and report both what
    is visible (the depth reached) and what it cost (the pull, the lag)."""
    n = len(verts)
    y = verts[:, 1]
    y0, y1 = y.min(), y.max()
    fixed = (y < y0 + 1e-6).astype(np.int32)

    top = y > y1 - 1e-6
    ctr = verts[top].mean(axis=0)
    grabbed = np.where(top & (np.linalg.norm(verts - ctr, axis=1) < radius))[0]
    if len(grabbed) == 0:
        raise RuntimeError('grab radius caught no vertices')

    sim = fk.make_sim(verts, tets, young_modulus=E_MOD, poisson_ratio=nu,
                      fixed=fixed, volumetric=volumetric)
    _load(sim, verts.astype(np.float64))

    goal = verts[grabbed].astype(np.float64).copy()
    goal[:, 1] -= depth                       # cursor pushed INTO the body
    c = 2.0 * np.sqrt(K_ACCEL)
    peak_pull, capped, peak_lag = 0.0, 0, 0

    for f in range(STEPS):
        pos = sim.positions.to_numpy()[grabbed].astype(np.float64)
        vel = sim.velocities.to_numpy()
        spring = K_ACCEL * (goal - pos)
        mag = np.linalg.norm(spring, axis=1)
        over = mag > A_MAX
        if over.any():
            spring[over] *= (A_MAX / mag[over])[:, None]
            capped += 1
        peak_pull = max(peak_pull, float(mag.max()))
        peak_lag = max(peak_lag, float(np.abs(goal - pos).max()))
        vel[grabbed] += (spring - c * vel[grabbed]) * DT
        sim.velocities.from_numpy(vel)
        sim.step(DT, DAMPING, VMAX, CG)

    pos = sim.positions.to_numpy()[:n].astype(np.float64)
    reached = float((verts.astype(np.float64)[grabbed, 1]
                     - pos[grabbed, 1]).mean())
    # How far the material was pushed sideways, which is where an
    # incompressible body has to put the volume it cannot absorb.
    free = (fixed == 0)
    r = verts.astype(np.float64)
    radial0 = np.linalg.norm(r[free][:, [0, 2]] - ctr[[0, 2]], axis=1)
    radial1 = np.linalg.norm(pos[free][:, [0, 2]] - ctr[[0, 2]], axis=1)
    bulge = float((radial1 - radial0).max())
    return reached, bulge, peak_pull, capped / STEPS, peak_lag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-volumetric', dest='volumetric',
                    action='store_false', default=True,
                    help='leave the lambda term off, which is what happens '
                         'without --volumetric: the ratio is then inert')
    ap.add_argument('--nus', type=str, default=None,
                    help='comma separated, e.g. 0.0,0.49')
    ap.add_argument('--no-poke', dest='poke', action='store_false',
                    default=True,
                    help='skip the indentation run, which is the expensive '
                         'one, when only the material numbers are wanted')
    args = ap.parse_args()
    nus = tuple(float(v) for v in args.nus.split(',')) if args.nus else NUS

    bar = fk.grid_mesh(20, 2, 2, size=(1.0, 0.1, 0.1))
    blk = fk.grid_mesh(8, 8, 8, size=(1.0, 1.0, 1.0))
    print('bar %d verts / %d tets   block %d verts / %d tets'
          % (len(bar[0]), len(bar[1]), len(blk[0]), len(blk[1])))
    print('E = %.4g, volumetric %s, %d steps per configuration, cg_iters %d'
          % (E_MOD, 'ON' if args.volumetric else 'OFF', STEPS, CG))
    print('%d ratios x 3 measurements; each ratio compiles its own kernels, '
          'so expect a few minutes each\n' % len(nus), flush=True)

    rows = []
    for nu in nus:
        t0 = time.time()
        print('  nu = %.2f ...' % nu, end='', flush=True)
        ns, lat = nu_from_stress(blk[0], blk[1], nu, args.volumetric)
        ne, axial, resid = nu_effective(bar[0], bar[1], nu, args.volumetric)
        bulk, shear = bulk_vs_shear(bar[0], bar[1], nu, args.volumetric)
        if args.poke:
            dep, bul, pull, cap, lag = indent(blk[0], blk[1], nu,
                                              args.volumetric)
        else:
            dep = bul = pull = cap = lag = float('nan')
        rows.append((nu, ne, resid, bulk, shear, dep, bul, pull, cap, lag,
                     axial, ns))
        print(' %.0f s' % (time.time() - t0), flush=True)

    print('\nTHE MATERIAL: is the requested ratio realised by the solver?')
    print('nu_eff is the material, from zero lateral traction under a')
    print('homogeneous strain. confined is the same bar pinned at both ends,')
    print('which is a STRUCTURE and is allowed to exceed 0.5.')
    print('%6s %10s %9s %10s %12s %12s %11s'
          % ('nu', 'nu_eff', 'error', 'confined', 'bulk force',
             'shear force', 'bulk/shear'))
    print('-' * 76)
    for nu, ne, resid, bulk, shear, _, _, _, _, _, axial, ns in rows:
        err = ns - nu
        print('%6.2f %10.4f %+9.4f %10.4f %12.4g %12.4g %11.2f%s'
              % (nu, ns, err, ne, bulk, shear, bulk / shear,
                 '   <-- IMPOSSIBLE for an isotropic solid'
                 if ns > 0.5 + 1e-3 else ''))

    print('\nTHE POKE: pin the base, pull a patch of the top face down 0.300')
    print('%6s %11s %10s %12s %10s %11s'
          % ('nu', 'depth seen', 'bulge', 'peak pull', 'capped', 'cursor lag'))
    print('-' * 66)
    for nu, _, _, _, _, dep, bul, pull, cap, lag, _, _ in rows:
        print('%6.2f %11.4f %10.4f %12.1f %9.0f%% %11.4f'
              % (nu, dep, bul, pull, 100 * cap, lag))

    print()
    lo, hi = rows[0], rows[-1]
    print('Across nu = %.2f to %.2f:' % (lo[0], hi[0]))
    print('  nu_eff       %.4f -> %.4f  (material)' % (lo[11], hi[11]))
    print('  confined     %.4f -> %.4f  (structure, both ends pinned)'
          % (lo[1], hi[1]))
    print('  bulk force   x%.2f    shear force x%.2f'
          % (hi[3] / lo[3], hi[4] / lo[4]))
    print('  depth seen   x%.3f   <-- what the eye follows'
          % (hi[5] / lo[5] if lo[5] else float('nan')))
    print('  sideways bulge x%.2f' % (hi[6] / lo[6] if lo[6] else float('nan')))
    print('  peak pull    x%.2f   <-- NOT a material observable, see below'
          % (hi[7] / lo[7]))
    print()
    print('peak pull is k_accel times the distance the cursor ran ahead, and')
    print('the cursor distance is commanded, not earned. When the actuator')
    print('never saturates (capped 0%) and never catches up (lag = the full')
    print('commanded depth), that product is the same whatever the material')
    print('does, so the printed "peak pull" in the inspector reports the')
    print('cursor and not the stiffness. The depth reached and the sideways')
    print('bulge are the observables that respond.')
    print()
    depth_ratio = (hi[5] / lo[5]) if lo[5] else float('nan')
    if hi[11] - lo[11] < 0.1:
        print('nu_eff barely moved: the ratio is NOT reaching the material,')
        print('or the elements lock hard enough to refuse it. Either way this')
        print('is not a question of what is visible.')
    elif abs(depth_ratio - 1.0) < 0.15:
        print('nu_eff tracks the request, so the material is right, and the')
        print('poke depth hardly changes. The actuator is position seeking:')
        print('it drags the patch to the cursor whatever the material does,')
        print('so the material shows up in the pull and the lag, not the')
        print('shape. Read the [Drag] force mode line, not the picture.')
    else:
        print('nu_eff tracks the request AND the poke depth changes, so the')
        print('difference IS visible at this load; the interactive poke must')
        print('differ from this one somehow.')


if __name__ == '__main__':
    main()
