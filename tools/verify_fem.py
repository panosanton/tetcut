"""
FEM verification report: runs the full measurements behind the pytest suite in
`tests/` and prints them as tables for the thesis.

The pytest suite asserts; this script reports. The ladders here are longer than
the ones the suite uses, because the suite has to stay quick.

    python tools/verify_fem.py                 # everything
    python tools/verify_fem.py --skip cantilever
    python tools/verify_fem.py --json out.json

Sections:
  1. rigid-motion invariance, including the far-field translation limit
  2. patch test, with the float32 non-determinism floor
  3. element-shape degradation (the sliver curve)
  4. material model: what nu and E actually do
  5. cantilever convergence against Euler-Bernoulli
  6. stiffness operator: symmetry, definiteness, the missing dR/dF
  7. volumetric term: whether enabling it causes locking

Run from the tetcut repository root.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# tetcut itself is installed; only the test helpers need locating.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / 'tests') not in sys.path:
    sys.path.insert(0, str(_ROOT / 'tests'))

import femkit as fk  # noqa: E402  (needs the sys.path setup above)


E_REF, NU_REF = 1.0e5, 0.3


def hdr(title):
    print()
    print('=' * 78)
    print(title)
    print('=' * 78, flush=True)


# ----------------------------------------------------------------------
def section_invariance(out):
    hdr('1. Rigid-motion invariance (spurious force / force from a 1% stretch)')
    rows = []
    for name, (verts, tets) in (('single tet', fk.single_tet()),
                                ('grid 3x3x3', fk.grid_mesh(3, 3, 3)[:2])):
        sim = fk.make_sim(verts, tets, E_REF, NU_REF)
        ref = fk.force_scale(sim, verts, 0.01)
        print('\n  %s (%d verts, %d tets), reference force %.4g N'
              % (name, len(verts), len(tets), ref), flush=True)
        cases = [
            ('identity', np.eye(3), (0, 0, 0)),
            ('translate 0.1', np.eye(3), (0.1, -0.2, 0.3)),
            ('translate 10', np.eye(3), (10.0, -10.0, 10.0)),
            ('rotate 90 about z', fk.rotation_matrix((0, 0, 1), np.pi / 2), (0, 0, 0)),
            ('rotate 37 about (1,2,3)', fk.rotation_matrix((1, 2, 3), np.radians(37)), (0, 0, 0)),
            ('rotate 180 about (1,1,0)', fk.rotation_matrix((1, 1, 0), np.pi), (0, 0, 0)),
            ('rotate + translate', fk.rotation_matrix((1, 2, 3), np.radians(37)), (5.0, -3.0, 2.0)),
        ]
        for label, A, b in cases:
            m = float(np.abs(fk.elastic_forces(sim, fk.apply_affine(verts, A, b))).max())
            print('    %-26s %10.3g N   %10.3g' % (label, m, m / ref), flush=True)
            rows.append(dict(mesh=name, case=label, force=m, ratio=m / ref))
        rng = np.random.default_rng(0)
        worst = max(float(np.abs(fk.elastic_forces(
            sim, fk.apply_affine(verts, fk.rotation_matrix(
                rng.normal(size=3), rng.uniform(0, 2 * np.pi))))).max())
            for _ in range(50))
        print('    %-26s %10.3g N   %10.3g' % ('worst of 50 random rots', worst, worst / ref), flush=True)
        rows.append(dict(mesh=name, case='worst of 50 random rotations',
                         force=worst, ratio=worst / ref))

    print('\n  Far-field translation (grid 3x3x3): float32 cancellation', flush=True)
    verts, tets, _ = fk.grid_mesh(3, 3, 3)
    sim = fk.make_sim(verts, tets, E_REF, NU_REF)
    ref = fk.force_scale(sim, verts, 0.01)
    far = []
    for off in (0.1, 1.0, 10.0, 100.0, 1000.0):
        m = float(np.abs(fk.elastic_forces(
            sim, fk.apply_affine(verts, np.eye(3), (off, -off, off)))).max())
        print('    offset %8g      %10.3g N   %10.3g' % (off, m, m / ref), flush=True)
        far.append(dict(offset=off, force=m, ratio=m / ref))
    out['invariance'] = dict(cases=rows, far_translation=far)


# ----------------------------------------------------------------------
def section_patch(out):
    hdr('2. Patch test (uniform affine deformation, grid 3x3x3)')
    A = np.array([[1.020, 0.010, 0.000],
                  [0.000, 0.990, 0.015],
                  [0.005, 0.000, 1.010]])
    nx = ny = nz = 3
    verts, tets, vid = fk.grid_mesh(nx, ny, nz)
    mu, _, _ = fk.effective_constants(E_REF, NU_REF)
    sim = fk.make_sim(verts, tets, E_REF, NU_REF)
    ref = fk.force_scale(sim, verts, 0.01)
    x = fk.apply_affine(verts, A)
    f = fk.elastic_forces(sim, x)
    fr = fk.reference_forces_vec(verts, tets, x, mu)
    inter = fk.interior_nodes(nx, ny, nz, vid)

    worstF = 0.0
    for c in tets:
        i0, i1, i2, i3 = (int(q) for q in c)
        Dm = np.column_stack([verts[i0] - verts[i3], verts[i1] - verts[i3],
                              verts[i2] - verts[i3]]).astype(np.float64)
        Ds = np.column_stack([x[i0] - x[i3], x[i1] - x[i3],
                              x[i2] - x[i3]]).astype(np.float64)
        worstF = max(worstF, float(np.abs(Ds @ np.linalg.inv(Dm) - A).max()))

    runs = [fk.elastic_forces(sim, x) for _ in range(20)]
    spread = max(float(np.abs(r - runs[0]).max()) for r in runs)

    res = dict(
        reference_force=ref,
        interior_nodes=int(len(inter)),
        max_F_minus_A=worstF,
        interior_force=float(np.abs(f[inter]).max()),
        boundary_force=float(np.abs(f).max()),
        gpu_vs_numpy=float(np.abs(f - fr).max()),
        nondeterminism=spread,
    )
    print('  interior nodes                        %d' % res['interior_nodes'])
    print('  max |F - A| over elements             %.4g   (exact for linear tets)' % res['max_F_minus_A'])
    print('  max |force| on interior nodes         %.4g  = %.3g of reference'
          % (res['interior_force'], res['interior_force'] / ref))
    print('  max |force| anywhere (boundary)       %.4g  = %.3g of reference'
          % (res['boundary_force'], res['boundary_force'] / ref))
    print('  max |GPU - float64 NumPy| per node    %.4g  = %.3g of reference'
          % (res['gpu_vs_numpy'], res['gpu_vs_numpy'] / ref))
    print('  float32 atomic-scatter spread, 20x    %.4g  = %.3g of reference'
          % (spread, spread / ref), flush=True)
    out['patch'] = res


# ----------------------------------------------------------------------
def section_slivers(out):
    hdr('3. Element-shape degradation: rigid-rotation error vs aspect ratio')
    Q = fk.rotation_matrix((1, 2, 3), np.radians(37))
    print('  %10s %12s %12s %14s %12s' %
          ('aspect', 'rest vol', 'ref force', 'spurious force', 'ratio'), flush=True)
    rows = []
    for asp in (1, 3, 10, 30, 100, 300, 1000, 3000, 10000):
        verts, tets = fk.sliver_tet(asp)
        sim = fk.make_sim(verts, tets, E_REF, NU_REF)
        W = float(sim._W.to_numpy()[0])
        ref = fk.force_scale(sim, verts, 0.01)
        m = float(np.abs(fk.elastic_forces(sim, fk.apply_affine(verts, Q))).max())
        print('  %10g %12.4g %12.4g %14.4g %12.4g' % (asp, W, ref, m, m / ref), flush=True)
        rows.append(dict(aspect=asp, rest_volume=W, reference=ref,
                         spurious=m, ratio=m / ref))
    print('\n  Crossover (spurious force exceeds a real 1% strain) at aspect ~1000.')
    print('  Observed needle faces during cutting are aspect ~30, ratio ~1e-3.')
    print('  Beyond aspect ~1e4 the reference is itself noise; the ratio saturates.', flush=True)
    out['slivers'] = rows


# ----------------------------------------------------------------------
def section_material(out):
    hdr('4. Material model, lambda = 0 (the HARNESS default, not the '
        'simulator default): no volumetric term, so nu_eff = 0 '
        'and E_eff = E/(1+nu)')
    verts, tets, vid = fk.grid_mesh(3, 3, 3)
    x = fk.apply_affine(verts, np.diag([1.01, 1.0, 1.0]))
    print('  %6s %14s %14s %14s %12s' %
          ('nu', 'mu', 'max|f|', 'f(0)/f(nu)', 'E_eff'), flush=True)
    base = None
    rows = []
    for nu in (0.0, 0.1, 0.3, 0.45, 0.49):
        mu, e_eff, _ = fk.effective_constants(1.0e5, nu)
        m = float(np.abs(fk.elastic_forces(fk.make_sim(verts, tets, 1.0e5, nu), x)).max())
        base = m if base is None else base
        print('  %6.2f %14.6g %14.6g %14.6f %12.6g   (expected ratio %.5f)'
              % (nu, mu, m, base / m, e_eff, 1.0 + nu), flush=True)
        rows.append(dict(nu=nu, mu=mu, force=m, ratio=base / m, e_eff=e_eff))
    print('\n  Lateral traction under pure uniaxial stretch (should be zero for nu_eff=0):', flush=True)
    for nu in (0.0, 0.3, 0.49):
        sim = fk.make_sim(verts, tets, 1.0e5, nu)
        ref = fk.force_scale(sim, verts, 0.01)
        f = fk.elastic_forces(sim, x)
        lateral = np.array([vid(i, 3, k) for k in range(4) for i in range(1, 3)])
        axial = np.array([vid(3, j, k) for k in range(4) for j in range(4)])
        print('    nu=%.2f  lateral %.3g of ref,  axial %.3g of ref'
              % (nu, np.abs(f[lateral]).max() / ref, np.abs(f[axial]).max() / ref), flush=True)
    out['material'] = rows


# ----------------------------------------------------------------------
def section_operator(out):
    hdr('6. Stiffness operator: symmetry, definiteness, missing dR/dF')
    verts, tets, vid = fk.grid_mesh(10, 1, 1, size=(1.0, 0.1, 0.1))
    fixed = np.zeros(len(verts), dtype=np.int32)
    for k in range(2):
        for j in range(2):
            fixed[vid(0, j, k)] = 1
    mu, _, _ = fk.effective_constants(E_REF, NU_REF)
    J = fk.assemble_stiffness(verts, tets, mu)
    free = np.flatnonzero(np.repeat(fixed == 0, 3))
    Kff = (-J)[free][:, free].toarray()
    ev = np.linalg.eigvalsh(0.5 * (Kff + Kff.T))

    theta = 1.0e-3
    Q = fk.rotation_matrix((0, 1, 0), theta)
    u_rot = (fk.apply_affine(verts, Q).astype(np.float64) - verts.astype(np.float64)).reshape(-1)
    u_str = (fk.apply_affine(verts, np.diag([1 + theta, 1, 1])).astype(np.float64)
             - verts.astype(np.float64)).reshape(-1)
    u_rot /= np.linalg.norm(u_rot[free])
    u_str /= np.linalg.norm(u_str[free])
    r_rot = float(np.linalg.norm((J @ u_rot)[free]))
    r_str = float(np.linalg.norm((J @ u_str)[free]))

    sim = fk.make_sim(verts, tets, E_REF, NU_REF)
    ref = fk.force_scale(sim, verts, 0.01)
    true_rot = float(np.abs(fk.elastic_forces(sim, fk.apply_affine(verts, Q))).max())

    res = dict(asymmetry=float(abs(J - J.T).max() / abs(J).max()),
               eig_min=float(ev.min()), eig_max=float(ev.max()),
               condition=float(ev.max() / ev.min()),
               K_response_rotation=r_rot, K_response_stretch=r_str,
               true_response_rotation_ratio=true_rot / ref)
    print('  relative asymmetry |K-K^T|/|K|              %.3g' % res['asymmetry'])
    print('  eigenvalues of -K on free DOFs              min %.4g  max %.4g'
          % (res['eig_min'], res['eig_max']))
    print('  condition number                            %.4g' % res['condition'])
    print('  positive definite                           %s'
          % ('yes' if res['eig_min'] > 0 else 'NO'))
    print('\n  Response to a unit rigid-rotation field     %.4g' % r_rot)
    print('  Response to a unit stretch field            %.4g' % r_str)
    print('  Ratio (0 would mean dR/dF is included)      %.4g' % (r_rot / r_str))
    print('  True force response to the same rotation    %.3g of reference'
          % res['true_response_rotation_ratio'])
    print('\n  K is SPD, so an indefinite p^T A p in CG cannot come from the model;')
    print('  it must come from non-finite B/W or float32 loss of orthogonality.', flush=True)
    out['operator'] = res


# ----------------------------------------------------------------------
def section_cantilever(out):
    hdr('5. Cantilever under self-weight vs Euler-Bernoulli')
    L, BW, HH = 1.0, 0.1, 0.1
    RHO, G, NU, E = 1000.0, 9.81, 0.0, 7.36e7
    mu, e_eff, _ = fk.effective_constants(E, NU)
    I = BW * HH ** 3 / 12.0
    analytic = (RHO * BW * HH * G) * L ** 4 / (8.0 * e_eff * I)
    print('  beam %g x %g x %g, rho=%g, g=%g, E=%.4g (nu=0 so E_eff=E)'
          % (L, BW, HH, RHO, G, E))
    print('  I=%.4g, q=%.4g N/m, Euler-Bernoulli tip = %.6g m (L/%.0f)'
          % (I, RHO * BW * HH * G, analytic, L / analytic))
    print('  Solved in float64: float32 cannot resolve this equilibrium.')
    print('\n  %-10s %6s %7s %13s %8s %11s %7s' %
          ('cells', 'verts', 'tets', 'tip (m)', 'ratio', 'residual', 'iters'), flush=True)
    rows = []
    for (nx, ny, nz) in [(5, 1, 1), (10, 1, 1), (10, 2, 2), (20, 2, 2),
                         (40, 4, 4), (60, 6, 6)]:
        t0 = time.time()
        verts, tets, vid = fk.grid_mesh(nx, ny, nz, size=(L, BW, HH))
        n = len(verts)
        fixed = np.zeros(n, dtype=np.int32)
        for k in range(nz + 1):
            for j in range(ny + 1):
                fixed[vid(0, j, k)] = 1
        sim = fk.make_sim(verts, tets, E, NU, density=RHO, fixed=fixed)
        masses = sim._masses.to_numpy()[:n].astype(np.float64)
        fext = np.zeros((n, 3))
        fext[:, 2] = -G * masses
        pos, it, r = fk.static_solve(verts, tets, mu, fext, fixed,
                                     tol=1.0e-10, max_iter=4000)
        tip = [vid(nx, j, k) for k in range(nz + 1) for j in range(ny + 1)]
        dz = -float(np.mean(pos[tip, 2] - verts[tip, 2]))
        print('  %-10s %6d %7d %13.6g %8.4f %11.2g %7d  (%.1fs)'
              % ('%dx%dx%d' % (nx, ny, nz), n, len(tets), dz, dz / analytic,
                 r, it, time.time() - t0), flush=True)
        rows.append(dict(cells=[nx, ny, nz], verts=n, tets=len(tets), tip=dz,
                         ratio=dz / analytic, residual=r, iters=it))
    print('\n  Linear tetrahedra cannot represent a bending strain field within an')
    print('  element, so they are too stiff and approach the analytical value from')
    print('  below. The convergence trend is the result; a single coarse number is not.', flush=True)
    out['cantilever'] = dict(analytic_tip=analytic, levels=rows)


def section_locking(out):
    hdr('7. Volumetric term: does enabling it cause locking?')
    L, BW, HH = 1.0, 0.1, 0.1
    RHO, G, E_TARGET = 1000.0, 9.81, 7.36e7
    analytic = (RHO * BW * HH * G) * L ** 4 / (8.0 * E_TARGET * BW * HH ** 3 / 12.0)
    print('  All rows at the SAME realised Young modulus (%.4g), so the' % E_TARGET)
    print('  Euler-Bernoulli deflection is %.6g m throughout and the only' % analytic)
    print('  variable is the Poisson effect. Ratios below 1 are element error.')
    print()
    print('  %-16s %-9s %11s %8s %10s' %
          ('config', 'cells', 'tip (m)', 'ratio', 'residual'), flush=True)
    rows = []
    for label, vol, nu in [('off, nu=0.3', False, 0.3), ('on,  nu=0.0', True, 0.0),
                           ('on,  nu=0.3', True, 0.3), ('on,  nu=0.45', True, 0.45),
                           ('on,  nu=0.49', True, 0.49)]:
        e_nom = E_TARGET if vol else E_TARGET * (1.0 + nu)
        mu, e_eff, _ = fk.effective_constants(e_nom, nu, vol)
        lam = fk.lame_lambda(e_nom, nu) if vol else 0.0
        for (nx, ny, nz) in [(10, 1, 1), (20, 2, 2), (40, 4, 4)]:
            verts, tets, vid = fk.grid_mesh(nx, ny, nz, size=(L, BW, HH))
            n = len(verts)
            fixed = np.zeros(n, dtype=np.int32)
            for k in range(nz + 1):
                for j in range(ny + 1):
                    fixed[vid(0, j, k)] = 1
            sim = fk.make_sim(verts, tets, e_nom, nu, density=RHO, fixed=fixed,
                              volumetric=vol)
            masses = sim._masses.to_numpy()[:n].astype(np.float64)
            fext = np.zeros((n, 3))
            fext[:, 2] = -G * masses
            pos, _it, r = fk.static_solve(verts, tets, mu, fext, fixed,
                                          tol=1.0e-10, max_iter=3000, lam=lam)
            tip = [vid(nx, j, k) for k in range(nz + 1) for j in range(ny + 1)]
            dz = -float(np.mean(pos[tip, 2] - verts[tip, 2]))
            print('  %-16s %-9s %11.5g %8.4f %10.2g'
                  % (label, '%dx%dx%d' % (nx, ny, nz), dz, dz / analytic, r), flush=True)
            rows.append(dict(config=label, volumetric=vol, nu=nu,
                             cells=[nx, ny, nz], tip=dz, ratio=dz / analytic,
                             residual=r))
        print(flush=True)
    print('  Reading: "on, nu=0.0" must reproduce "off, nu=0.3" exactly (lambda=0).')
    print('  Locking is mild at nu=0.3 and severe near the incompressible limit,')
    print('  and refinement does not cure it. This is why the volumetric term was', flush=True)
    print('  once disabled by default; it is ENABLED in the delivered module, and', flush=True)
    print('  the locking measured here is the price of realising (E, nu).', flush=True)
    out['locking'] = dict(analytic_tip=analytic, rows=rows)


SECTIONS = {
    'locking': section_locking,
    'invariance': section_invariance,
    'patch': section_patch,
    'slivers': section_slivers,
    'material': section_material,
    'cantilever': section_cantilever,
    'operator': section_operator,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--skip', nargs='*', default=[], choices=sorted(SECTIONS),
                    help='sections to skip (cantilever is the slow one)')
    ap.add_argument('--only', nargs='*', default=None, choices=sorted(SECTIONS),
                    help='run only these sections')
    ap.add_argument('--json', default=None, help='also write the results here')
    args = ap.parse_args()

    wanted = args.only if args.only else [s for s in SECTIONS if s not in args.skip]
    out = {}
    t0 = time.time()
    for name in ['invariance', 'patch', 'slivers', 'material', 'cantilever',
                 'operator', 'locking']:
        if name in wanted:
            SECTIONS[name](out)
    print('\nTotal %.1f s' % (time.time() - t0))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2), encoding='utf-8')
        print('Wrote %s' % args.json)


if __name__ == '__main__':
    main()
