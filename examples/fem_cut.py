"""
Taichi FEM Simulation — Randomised Blade Cut

Uses FEMMethod (corotational FEM, implicit Euler, CG solver) rather
than the spring-mass backend. SpringMassMethod is implemented in
tetcut.methods.simulation_method, but no example script ships for it.

FEM params:
    young_modulus  — stiffness in Pa (default 5e4)
    poisson_ratio  — compressibility (0.4 = rubber-like)
    density        — kg/m³, distributed by tet volume
    time_step      — frame dt (implicit solver: larger dt is fine)
    cg_iters       — max CG iterations per step

Controls:
    Mouse (right-click drag) - rotate camera
    WASD  - move camera
    F     - poke the top of the mesh downward
    B     - start / pause progressive blade cut
    Close window to exit
"""

import argparse
import numpy as np
import glm

from pyGandalf.core.application import Application
from pyGandalf.core.opengl_window import OpenGLWindow

from pyGandalf.systems.link_system import LinkSystem
from pyGandalf.systems.transform_system import TransformSystem
from pyGandalf.systems.camera_system import CameraSystem
from tetcut.render.camera_controller import TetCutCameraControllerSystem
from tetcut.render import figure_mode as _figmode
from pyGandalf.systems.opengl_rendering_system import OpenGLStaticMeshRenderingSystem
from pyGandalf.systems.light_system import LightSystem

from pyGandalf.renderer.opengl_renderer import OpenGLRenderer

from pyGandalf.scene.scene import Scene
from pyGandalf.scene.scene_manager import SceneManager
from pyGandalf.scene.components import *

from pyGandalf.utilities.opengl_material_lib import OpenGLMaterialLib, MaterialData
from pyGandalf.utilities.opengl_texture_lib import OpenGLTextureLib, TextureData
from pyGandalf.utilities.opengl_shader_lib import OpenGLShaderLib
from pyGandalf.utilities.definitions import SHADERS_PATH
from tetcut.assets import models_path, shaders_path
from tetcut.meshing import build_tetrahedral
# Module scope on purpose: the run log is touched at several points in main(),
# the earliest right after the window is created, so a local import later in
# the function would shadow it and fail with UnboundLocalError.
from tetcut import bench_utils as _bench
from pyGandalf.utilities.logger import logger

from tetcut.render.simulation_system import (
    TaichiSimulationComponent,
    TaichiSimulationSystem,
    _extract_boundary_faces,
    _compute_normals,
)
from tetcut.methods.simulation_method import FEMMethod


def _random_cut_plane(rng: np.random.Generator, depth_range: float = 0.7):
    normal = rng.standard_normal(3).astype(np.float32)
    normal /= np.linalg.norm(normal)
    offset = rng.uniform(-depth_range, depth_range)
    origin = (normal * offset).astype(np.float32)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(normal, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    blade_dir = ref - float(np.dot(ref, normal)) * normal
    blade_dir /= np.linalg.norm(blade_dir)
    return normal, origin, blade_dir


# Verified target_faces per mesh (None = use mesh as-is)
MESH_CONFIG = {
    'sphere':                   None,
    'Armadillo_verysimplified': None,
    'dragon_clean':             1500,
    'liver-smooth':             3500,
    'Armadillo_simplified':     None,
    '_bunny_jacobson':          15000,
    '_bunny_jacobson_full':     None,   # no simplification -- stress test
}

# Map mesh names to OBJ filenames (defaults to same name if not listed)
MESH_FILE = {
    '_bunny_jacobson_full': '_bunny_jacobson',
}


def main():
    parser = argparse.ArgumentParser(description='FEM cut simulation')
    parser.add_argument('--mesh', default='sphere',
                        choices=list(MESH_CONFIG.keys()),
                        help='Mesh to simulate (default: sphere)')
    parser.add_argument('--seed', type=int, default=5,
                        help='RNG seed for cut plane ANGLES (default: 5)')
    parser.add_argument('--auto-cut', action='store_true', default=False,
                        help='Explosion repro harness: fire --auto-cut-num '
                             'cuts automatically. Angles from --seed '
                             '(unchanged); the per-cut frame delay from a '
                             'SEPARATE --timing-seed.')
    # Was a hardcoded NUM_CUTS = 3. A defect that shows on the FIRST cut is
    # cheaper and cleaner to study one cut at a time: later cuts move the
    # vertex indices, so a pick taken after cut 3 cannot be compared with one
    # taken after cut 1. Default unchanged, so the repro harness behaves as
    # before unless this is passed.
    parser.add_argument('--auto-cut-num', dest='auto_cut_num', type=int,
                        default=3,
                        help='How many automatic cuts to fire (default: 3). '
                             'Use 1 to study a defect that appears on the '
                             'first cut without later cuts renumbering the '
                             'vertices under a pick.')
    parser.add_argument('--auto-cut-max-delay', dest='auto_cut_max_delay',
                        type=int, default=40,
                        help='Upper bound in frames on the random delay '
                             'before each automatic cut (default: 40).')
    parser.add_argument('--timing-seed', type=int, default=0,
                        help='Seed for the auto-cut TIMING rng (delay before each '
                             'cut, [0,--auto-cut-max-delay] frames). Bump until '
                             'a run explodes.')
    parser.add_argument('--force-trace', action='store_true', default=False,
                        help='Debug: trace every force-manip site and report the '
                             'FIRST one each frame that makes forces/velocities/'
                             'positions go bad (sniffed from argv at import).')
    parser.add_argument('--tangent-trace', action='store_true', default=False,
                        help='Debug: per-step report on the corotational '
                             'tangent -- whether its cached per-element data '
                             'went non-finite, and whether p^T A p ever left '
                             'the positive half-line (which breaks CG). Also '
                             'useful WITHOUT --corotational-tangent, as the '
                             'control (sniffed from argv at import).')
    # UNFINISHED -- kept for A/B comparison only, do not enable for real runs.
    #
    # Sets min_active_tets=2, which slaves vertices held by fewer than two
    # active tets, as sliver-only orphans already are. It does fix the artifact
    # it targets: a vertex held by a single active tet can rotate rigidly about
    # that tet's anchored edge at zero elastic cost (corotational FEM has no
    # stiffness against rigid rotation), and sinks about 8 mm into an old wound.
    #
    # Why it is off: pinning a vertex that STILL OWNS an active tet leaves that
    # tet's elastic force unbalanced, and a kinematic constraint always wins, so
    # the reaction is pumped into free neighbours every frame. Measured: pinned
    # orphan v48163 carrying |F|=288 on a mass of 2.6e-3 with a free tet-mate at
    # |v|=2.31, dragging whole islands away (fork commits 6d3a6dc, 6f0f368).
    #
    # The remaining sink is real but INVISIBLE -- what made the wound look wrong
    # was needle-face normals, fixed separately. Independently corroborated by
    # the element-shape sweep in the verification suite: at the aspect ratio of
    # real needle faces the force error is 1.0e-3 of a 1% strain.
    #
    # What would finish it, and has never been tried: replace the hard
    # constraint with soft coupling -- leave the vertex free and add a stiff
    # bilateral spring to its master inside the implicit system. A penalty
    # coupling cannot inject unbalanced force, since it acts equally and
    # oppositely on both vertices. See thesis-report/TODO.md (TODO-HINGE) for
    # the full proposal and the cheap validation experiment.
    parser.add_argument('--hinge-fix', dest='hinge_fix', action='store_true',
                        default=False,
                        help='UNFINISHED, off by default and not recommended: '
                             'slave under-determined (hinge) verts via '
                             'min_active_tets=2. Removes an invisible ~8 mm '
                             'wound sink but drags whole islands away, because '
                             'pinning a vert that still owns an active tet '
                             'injects the unbalanced force of that tet. '
                             'Kept for '
                             'A/B only; see thesis-report/TODO.md TODO-HINGE.')
    # --- material -------------------------------------------------------
    # The volumetric (lambda) term is ON by default, so (E, nu) are realised
    # as supplied. nu_eff measures 0.3000, 0.4500 and 0.4900 for those
    # requests, from zero lateral traction under a homogeneous strain
    # (tools/probe_poisson_visible.py). Without it the stress is
    # P = 2 mu (F - R), the Poisson ratio is inert, and the body has no
    # Poisson effect at all: it does not bulge when squeezed or thin when
    # stretched.
    #
    # The ratio DEFAULTS TO 0.3 rather than a tissue-like value, and the
    # reason is locking, not stability. The period-two instability that made
    # 0.4 and above unusable is closed (PSD-projected tangent), but linear
    # tetrahedra still cannot represent near-incompressible motion, and that
    # cost is measured against the analytical cantilever deflection on the
    # finest mesh (thesis Table 6.7):
    #
    #     nu = 0.0    0.812   baseline, no Poisson effect
    #     nu = 0.3    0.788   3% penalty      <- a real Poisson effect, cheap
    #     nu = 0.45   0.599   26% penalty
    #     nu = 0.49   0.290   64% penalty, 2.8x too stiff
    #
    # So 0.3 buys genuine volumetric coupling for almost nothing, while
    # tissue-like 0.45 to 0.5 is now stable but 26 to 64 per cent too stiff,
    # and closing that needs a mixed or stabilised element formulation this
    # work does not implement. Those numbers are from a STATIC cantilever;
    # nothing has yet measured what the term does across a cut.
    parser.add_argument('--volumetric', action='store_true', default=True,
                        help='Add the volumetric (lambda) stress term so the '
                             'Poisson ratio is actually realised. Now the '
                             'default, so this flag changes nothing; kept so '
                             'existing commands still run.')
    parser.add_argument('--no-volumetric', dest='volumetric',
                        action='store_false',
                        help='Drop the volumetric term, which makes the '
                             'Poisson ratio inert (nu_eff = 0) and the '
                             'realised modulus 2*mu. This is the material '
                             'every result up to the oscillation fix was '
                             'measured with.')
    parser.add_argument('--poisson-ratio', dest='poisson_ratio', type=float,
                        default=0.3,
                        help='Poisson ratio (default: 0.3, realised exactly, '
                             'about 3 percent too stiff from locking). 0.45 '
                             'is 26 percent too stiff and 0.49 is 64 percent, '
                             'and both need --corotational-tangent to stay '
                             'stable. INERT under --no-volumetric.')
    parser.add_argument('--young-modulus', dest='young_modulus', type=float,
                        default=None,
                        help='Young modulus in Pa (default: 3.5714e4, the '
                             'modulus the delivered configuration realises).')
    # The implicit solver's Jacobian holds the element rotation fixed at the
    # rest shape, so it describes a material that cannot rotate. Measured
    # against a central difference of the force it is 13% wrong at rest, 37%
    # wrong at a 25 degree rotation and 74% wrong squashed to 40%. That error
    # is harmless while lambda is zero and dominant once the volumetric term
    # is on, because lambda/mu = 2nu/(1-2nu) is 4 at nu=0.4, 9 at 0.45 and 49
    # at 0.49: the badly linearised term becomes the big one. Section 9.5 of
    # the thesis reports that a correct tangent does NOT fix the resulting
    # overshoot, so this is background, not the cause.
    #
    # The corotational tangent differentiates the rotation too, which makes
    # the operator exact to float precision wherever it is not projected. It is
    # ON by default since it was measured to take the reversing fraction from
    # 90.1% to 3.0% at nu=0.45 under a hard sustained pull, with the worst
    # det(F) from -20.9 to -3.0. It costs +4.0% per step. It does NOT cure
    # locking: nu=0.45 becomes usable, not correct.
    #
    # OFF by default, which is a trade rather than an oversight. The exact
    # tangent is CORRECT about rigid rotation, which costs no energy in a
    # corotational model, so it offers no resistance to the rotational zero
    # modes that sliver culling leaves behind and the collar artifact becomes
    # visible. The default tangent wrongly penalises rotation and so damps
    # those modes by m/(m + dt^2|K|) per step, hiding the artifact rather than
    # fixing it. That is acceptable at the default nu = 0.3, where
    # lambda/mu = 1.5; above about nu = 0.35 the volumetric term dominates the
    # badly linearised part and elements invert, so turn it back on there.
    # _warn_tangent_vs_poisson() says so at startup.
    parser.add_argument('--corotational-tangent', dest='corotational_tangent',
                        action='store_true', default=False,
                        help='Include dR/dF in the implicit Jacobian. More '
                             'accurate, and REQUIRED above nu~0.35 with '
                             '--volumetric: without it 9.6 per cent of '
                             'elements reverse at nu=0.4 and 90.1 at 0.45. '
                             'Expect the collar artifact to become visible, '
                             'since this tangent stops damping rotational '
                             'zero modes; pair with --island-reconnect.')
    parser.add_argument('--no-corotational-tangent', dest='corotational_tangent',
                        action='store_false',
                        help='Now the default; kept so existing commands and '
                             'scripts still run.')
    # OFF by default and UNVALIDATED. It holds a cut-made vertex pinned to its
    # edge interpolation until every one of its sub-tets has been born, which
    # removes a measured defect: 413 of 3,576 elements are born around an
    # already-drifted cut vertex at a median stretch of 5.9 and a max of
    # 1.08e4, against 1.27 for the 3,163 born cleanly. But that is NOT the
    # cause of the collar artifact, which turned out to be freely rotating
    # islands left by sliver culling (tools/probe_islands.py). Default off so
    # the island fix can be attributed cleanly; re-validate with
    # tools/probe_flyer.py on its own before turning it on.
    # OFF by default. Sliver culling can leave small groups of elements joined
    # to the mesh by one vertex or one edge, which corotational FEM lets
    # rotate at zero energy cost: 17 such groups on the bunny, 19 spurious
    # rotational zero modes (tools/probe_islands.py). Keeping back 30 culled
    # elements removes all of them and stopped the vertex that was visibly
    # swinging, but the remaining jaggedness is the same mechanism below the
    # topological threshold, and the detection pass stalls the cut when it
    # runs. With --corotational-tangent also off those modes are damped into
    # invisibility anyway. Enable both together or neither.
    parser.add_argument('--island-reconnect', dest='island_reconnect',
                        action='store_true', default=False,
                        help='Check connectivity before committing the sliver '
                             'cull and keep back elements whose removal would '
                             'leave a group attached by fewer than three '
                             'vertices. Pair with --corotational-tangent.')
    parser.add_argument('--cut-gate', dest='cut_vertex_gate',
                        action='store_true', default=False,
                        help='UNVALIDATED, off by default: hold a cut-made '
                             'vertex on its edge interpolation until every '
                             'one of its sub-tets has been born, instead of '
                             'releasing it at the first. Targets birth-impulse '
                             'strain, not the collar artifact.')
    # The exact tangent on its own is NOT safe to solve with: it has negative
    # eigenvalues wherever an element is in compression, which makes
    # A = M - dt^2 K indefinite and conjugate gradient invalid. Measured in
    # use: p^T A p = -2.65e4 at frame 416 of a drag, mesh gone that frame.
    # The projection removes exactly those eigenvalues and is on by default;
    # this flag turns it off so the two can be compared.
    parser.add_argument('--no-tangent-psd', dest='tangent_psd',
                        action='store_false', default=True,
                        help='Do NOT project the corotational tangent onto '
                             'the positive semi-definite cone. Measurement '
                             'only: without the projection A can be '
                             'indefinite and CG breaks down.')
    # The one hard fact about the volumetric oscillation: a tenfold smaller
    # time step prevents the inversions entirely under the same load, which
    # makes them an integration artifact rather than where the material wants
    # to go. This applies that finding only where it is needed. A frame is
    # taken, checked, and redone in substeps only if an element came out near
    # inversion, so a frame that was already fine pays one GPU reduction and
    # nothing else.
    # Adaptive substepping, triggered on the oscillation itself.
    #
    # Measured cause: the implicit step has a stability limit that the
    # volumetric term pushes below the shipped time step. Halving dt on an
    # ALREADY-oscillating region at nu=0.4 took it from 1005 per cent mean
    # strain with 46 inverted elements and growing, to rest with zero
    # inverted, within about twenty frames. The critical step is between
    # 0.0025 and 0.005 against a default of 0.01, which is also why the
    # oscillation appears between nu = 0.375 and 0.4: raising the Poisson
    # ratio raises lambda, which stiffens the material and lowers the limit
    # across the fixed step.
    #
    # So a frame that is alternating is thrown away and redone in substeps,
    # and a frame that is not pays one GPU reduction. An earlier version
    # triggered on det(F) instead and was useless: a hard pull inverts
    # elements at every Poisson ratio including nu = 0, so it fired on 99 per
    # cent of frames at thirty extra solves each.
    parser.add_argument('--adaptive-substeps', dest='adaptive_substeps',
                        type=int, default=0, metavar='N',
                        help='Redo an oscillating frame in N substeps '
                             '(0 = off, try 4). Costs one reduction per '
                             'frame plus real work only on frames that are '
                             'actually unstable.')
    parser.add_argument('--osc-threshold', dest='osc_threshold', type=int,
                        default=8, metavar='N',
                        help='How many vertices must flip-flop on CONSECUTIVE '
                             'frames before a frame counts as oscillating '
                             '(default 8). A count, not a fraction: the '
                             'oscillation is local and a global fraction is '
                             'diluted to nothing by the quiet rest of the '
                             'mesh.')
    parser.add_argument('--osc-hold-frames', dest='osc_hold_frames', type=int,
                        default=30, metavar='N',
                        help='Keep substepping for N frames after the last '
                             'detection (default 30). Recovery was measured '
                             'at about twenty frames of sustained fine '
                             'stepping; one fine frame between coarse ones '
                             'makes no progress.')
    # --- integrator, exposed for diagnosing the volumetric oscillation -----
    # The velocity clamp is applied in _integrate, AFTER _cg has solved the
    # implicit system. Implicit Euler's unconditional stability is a property
    # of the system that was solved; a clamp applied outside it is a hard
    # nonlinearity in the loop, so whenever it is active that guarantee is
    # void. Raising it is the direct test of whether it is sustaining a limit
    # cycle rather than merely bounding one.
    parser.add_argument('--drag-mode', dest='drag_mode', default='elastic',
                        choices=('elastic', 'rigid', 'force'),
                        help="Initial left-drag behaviour, also cycled with M. "
                             "'elastic' and 'rigid' pin the grabbed verts and "
                             "write them to the cursor, so the material cannot "
                             "resist at all. 'force' pulls them with a damped "
                             "spring and leaves them free, which is the mode "
                             "that can show real locking.")
    parser.add_argument('--drag-accel', dest='drag_accel', type=float,
                        default=200.0,
                        help='Pull strength for --drag-mode force, as an '
                             'acceleration in 1/s^2 (default: 200). Mass '
                             'independent on purpose: a fixed force would '
                             'fling near-zero-mass cut verts to the clamp.')
    parser.add_argument('--drag-max-accel', dest='drag_max_accel', type=float,
                        default=500.0,
                        help='Ceiling on the force-mode pull, in 1/s^2 '
                             '(default: 500). Without a ceiling the pull '
                             'grows with how far the cursor has run ahead of '
                             'a vertex that will not follow, so it eventually '
                             'overpowers any material. Lower it until the '
                             'oscillation stops: that value is the load the '
                             'material tolerates.')
    parser.add_argument('--v-max', dest='v_max', type=float, default=20.0,
                        help='Velocity clamp in m/s (default: 20). Applied '
                             'after the implicit solve, so it can sustain an '
                             'oscillation. Raise it to test whether it is in '
                             'the loop.')
    parser.add_argument('--time-step', dest='time_step', type=float,
                        default=0.01,
                        help='Frame dt in seconds (default: 0.01). Lower it '
                             'to test whether an overshoot is an integration '
                             'problem: implicit Euler with an inconsistent '
                             'Jacobian is not unconditionally stable, but it '
                             'does behave better at smaller dt.')
    # Both of these were hardcoded in the params block below, which made the
    # one experiment that separates the two explanations of a caving wound
    # face impossible to run. The opening impulse is a VELOCITY ADDED to every
    # newly broken seam vertex, the same amount for each, with no regard for
    # how much support that vertex has left after the sliver cull. With a ramp
    # it is added once per frame for ramp_frames frames, on top of whatever
    # velocity the vertex then has.
    #
    #   If a dent is one excursion against a weak stiffness, its depth follows
    #   the TOTAL impulse and barely moves when the same total is split into
    #   more frames.
    #   If it is a ratchet, each frame's addition re-excites a vertex the
    #   material could not arrest, and the depth grows with the frame count at
    #   fixed speed.
    #
    # So vary one against the other and read the dent:
    #   --opening-speed 5 --opening-ramp-frames 1
    #   --opening-speed 5 --opening-ramp-frames 20   (the old hardcoded pair)
    #   --opening-speed 5 --opening-ramp-frames 60
    # OFF by default: it changes the cut topology, so it stays opt-in until
    # the [CutShape] audit says it earns its place.
    parser.add_argument('--snap-tol', dest='snap_tol', type=float, default=0.1,
                        help='Snap an edge-plane crossing onto an existing '
                             'vertex when that vertex lies within this many '
                             'MEDIAN TET EDGE LENGTHS of the cut plane '
                             '(default 0.1; pass 0 to turn it off). '
                             'The test is on the '
                             'distance to the plane, as in Steinemann et al. '
                             'and Nienhuys, not on a fraction of the edge: a '
                             'long edge nearly parallel to the plane passes a '
                             'fractional test with its endpoint far off the '
                             'plane. Scaling by the median edge keeps the '
                             'number mesh-independent; the realised world '
                             'distance is printed. Stops needle sub-tets being '
                             'created rather than culling them after, which a '
                             'VOLUME threshold cannot do: a needle has MORE '
                             'volume than a regular tet, not less. Vertices of '
                             'the original boundary surface are never snapped, '
                             'so the cut rim and its slivers stay exactly as '
                             'the plane cuts them and the silhouette does not '
                             'move; only the interior of the wound surface '
                             'changes.')
    parser.add_argument('--no-snap-move', dest='snap_move',
                        action='store_false', default=True,
                        help='Leave a snapped vertex where it is instead of '
                             'projecting it onto the cut plane. Only has an '
                             'effect with --snap-tol. The projection is the '
                             'second half of the algorithm (Steinemann et al. '
                             'move the vertex onto the cutting surface; '
                             'Nienhuys projects it orthogonally onto the '
                             'scalpel path) and without it the wound surface '
                             'is not planar: measured on the bunny, 333 of '
                             '3253 wound faces tilt over a degree and the '
                             'worst stands 84 degrees off the cut plane. This '
                             'flag exists to A/B that, since the only vertices '
                             'moved are interior ones.')
    parser.add_argument('--blade-dt-clamp', dest='blade_dt_clamp', type=float,
                        default=0.05,
                        help='Upper bound in seconds on how much wall time one '
                             'frame may hand the blade (default: 0.05). The '
                             'blade is wall-clock paced while the solver is '
                             'fixed-step, so without this a single stall, for '
                             'instance the --island-reconnect connectivity '
                             'pass at the first blade advance, moves the '
                             'cursor past every seam pair and the whole cut '
                             'breaks in one step. 0 disables it.')
    parser.add_argument('--opening-speed', dest='opening_speed', type=float,
                        default=5.0,
                        help='Velocity in m/s added to each seam vertex when '
                             'its cutting spring breaks (default: 5.0). Set 0 '
                             'to break the springs and add nothing, which '
                             'leaves the mesh as it was before the cut.')
    parser.add_argument('--opening-ramp-frames', dest='opening_ramp_frames',
                        type=int, default=20,
                        help='Spread the opening velocity over this many '
                             'frames (default: 20), adding speed/frames each '
                             'frame. 1 applies it all in one go. Vary it '
                             'against --opening-speed to tell one excursion '
                             'from a ratchet.')
    parser.add_argument('--cg_iters', type=int, default=20,
                        help='CG solver iterations (default: 20; increase for larger/stiffer meshes)')
    parser.add_argument('--tet_scale', type=float, default=1.0,
                        help='Interior tet size relative to surface (default: 1.0; try 5-20 for fewer tets)')
    parser.add_argument('--debug-colors', action='store_true', default=False,
                        help='Enable per-face debug colors (green/blue/red) after cut')
    parser.add_argument('--culling', action='store_true', default=False,
                        help='Enable GL backface culling (default: off)')
    parser.add_argument('--profile-kernels', action='store_true', default=False,
                        help='Enable Taichi kernel_profiler (~halves fps; sniffed at import time)')
    # Resident-sliver bake is the verified-correct multi-cut path and is now the
    # DEFAULT. Keep slivers resident (physics-inert) across a bake so the baked
    # surface stays watertight. --carried-sliver-bake reverts to the abandoned
    # carried-surface snapshot (lose-lose: holes or overlaps) only for A/B repro.
    parser.add_argument('--carried-sliver-bake', dest='resident_sliver_bake',
                        action='store_false', default=True,
                        help='A/B repro only: revert to the abandoned carried-surface '
                             'bake (deletes slivers -> holes/overlaps on multi-cut). '
                             'Default is the resident-sliver bake, which is correct.')
    parser.add_argument('--no-bake-replacement', action='store_true', default=False,
                        help='Diagnostic: skip the sliver replacement-face patch in the '
                             'carried-surface bake, to test whether it is the source of '
                             'the post-cut-2 overlapping (non-manifold) faces.')
    parser.add_argument('--resident-legacy-surf', action='store_true', default=False,
                        help='A/B: on the resident path, recompute orig_surf_set from '
                             'baked topology (old behavior, doubles the old wound) instead '
                             'of carrying cut-1 clean surface (the fix).')
    parser.add_argument('--no-island-reattach', action='store_true', default=False,
                        help='A/B: disable severed-island reattachment. When on (default), '
                             'small mesh clusters whose only bridges to the body were '
                             'inerted slivers are kinematically slaved to the nearest body '
                             'vertex instead of drifting off as "flying tets".')
    parser.add_argument('--debug-show-dropped', action='store_true', default=False,
                        help='Render dropped faces in classification colors (magenta='
                             'pure-orig, cyan=collar-recon, orange=phantom-collar) so the '
                             'holes fill with pickable, color-coded faces. Ctrl+click a '
                             'face to dump its provenance + bake history.')
    parser.add_argument('--trace-orphan', type=int, default=-1, metavar='VERT_ID',
                        help='Print the full master-picking decision trail for this orphan '
                             'vertex id (from the pick tool) during cut setup.')
    # Default ON: keep a previous cut's wound flat-shaded across a bake so its rim
    # crease does not smooth out. --no-flat-old-wound reverts (render-only).
    parser.add_argument('--no-flat-old-wound', dest='flat_old_wound',
                        action='store_false', default=True,
                        help='Let a previous wound smooth out after a bake (revert the '
                             'flat-shaded rim crease). Render-only.')
    # Reproduce the needle-normal artefact (the "crater" on an old wound) by
    # letting needle faces back into the normal accumulation. Render-only, and
    # only useful for producing the before/after figure.
    parser.add_argument('--no-needle-normal-fix', dest='needle_normal_fix',
                        action='store_false', default=True,
                        help='Let needle faces (aspect > 10) contribute to '
                             'vertex normals again, reproducing the crater '
                             'artefact on an old wound. Render-only; for '
                             'figure capture, not for normal use.')
    # Frame the whole mesh instead of using the default close-in camera. The
    # default sits at z=5, which is inside a mesh whose diagonal is ~13 units,
    # so it is unusable for figures. Distance is computed from the bounds and
    # the field of view, so it works for any mesh.
    parser.add_argument('--frame-camera', dest='frame_camera',
                        action='store_true', default=False,
                        help='Place the camera to frame the whole mesh '
                             '(computed from its bounding box). Use for '
                             'screenshots; the default camera is tuned for '
                             'interactive work.')
    # Presentation styling for screenshots that go into a document. The
    # interactive defaults are a dark grey background, one overhead light and
    # a glossy material with no edges drawn, all of which read badly on a
    # printed page. See tetcut/render/figure_mode.py for what each one does
    # and why it is scene data rather than a modified shader.
    parser.add_argument('--figure-mode', dest='figure_mode',
                        action='store_true', default=False,
                        help='Light background, two-light rig, matte '
                             'material and a tetrahedron edge overlay. For '
                             'figures in a document; wrong for interactive '
                             'work. Pair with --frame-camera.')
    parser.add_argument('--no-figure-edges', dest='figure_edges',
                        action='store_false', default=True,
                        help='With --figure-mode, draw the surface without '
                             'the edge overlay. Only useful for showing what '
                             'the overlay adds.')
    parser.add_argument('--bench-json', dest='bench_json', default=None,
                        metavar='PATH',
                        help='Write every measurement this run produces to '
                             'PATH as JSON: per-phase frame times and the fps '
                             'they imply, cut setup, the blade sweep, memory, '
                             'the surface audit, plus the commit and '
                             'parameters that produced them. Without it the '
                             'numbers only reach the terminal, which is how '
                             'several of them were previously misattributed. '
                             'Pair it with --no-vsync for any fps figure.')
    parser.add_argument('--no-vsync', dest='vsync', action='store_false',
                        default=True,
                        help='Disable vertical sync. REQUIRED for any frame '
                             'rate that is going to be quoted: with vsync on '
                             'the frame time is clamped to the monitor '
                             'refresh interval, so the reading measures the '
                             'display and not the simulation. Left on by '
                             'default because it is the better interactive '
                             'experience.')
    args = parser.parse_args()

    if args.figure_mode:
        # The per-vertex colour path is what lets the wound surface be drawn
        # in a different colour from the outer surface, which is the only
        # thing that distinguishes them under even lighting. The flag is
        # render-side only: it picks a shader and adds a vertex attribute.
        args.debug_colors = True
        _figmode.apply_face_palette()

    mesh_name    = args.mesh
    target_faces = MESH_CONFIG[mesh_name]
    mesh_file    = MESH_FILE.get(mesh_name, mesh_name)

    logger.setLevel(logger.INFO)

    rng = np.random.default_rng(args.seed)
    normal, origin, blade_dir = _random_cut_plane(rng)

    print("=" * 50)
    print("FEM simulation — cut parameters:")
    print(f"  normal    = [{normal[0]:.3f}, {normal[1]:.3f}, {normal[2]:.3f}]")
    print(f"  origin    = [{origin[0]:.3f}, {origin[1]:.3f}, {origin[2]:.3f}]")
    print(f"  blade_dir = [{blade_dir[0]:.3f}, {blade_dir[1]:.3f}, {blade_dir[2]:.3f}]")
    print("=" * 50)

    Application().create(
        OpenGLWindow(f'Taichi FEM -- {mesh_name}', 1280, 720, args.vsync),
        OpenGLRenderer)
    # Record the display's refresh rate and the swap interval asked for, so
    # the frame-time distribution in the log can be tested against the monitor
    # instead of the reader having to take the flag's word for it.
    try:
        import glfw as _glfw
        _mode = _glfw.get_video_mode(_glfw.get_primary_monitor())
        _hz = getattr(_mode, 'refresh_rate', None)
        if _hz is None and _mode is not None:
            _hz = _mode[-1]
        _bench.set_refresh_hz(_hz)
        _bench.record_event('display', refresh_hz=_hz,
                            vsync_requested=bool(args.vsync),
                            swap_interval=1 if args.vsync else 0)
        print(f'[Bench] display {_hz} Hz, vsync '
              f'{"ON" if args.vsync else "OFF"}', flush=True)
    except Exception as _e:                                   # noqa: BLE001
        _bench.record_event('display', error=repr(_e),
                            vsync_requested=bool(args.vsync))

    scene = Scene('FEM Cut Simulation')

    root   = scene.enroll_entity()
    camera = scene.enroll_entity()
    sphere = scene.enroll_entity()
    light  = scene.enroll_entity()

    OpenGLTextureLib().build('white_texture', TextureData(
        image_bytes=0xffffffff.to_bytes(4, byteorder='big'), width=1, height=1))

    if args.debug_colors:
        OpenGLShaderLib().build('mesh_shader',
            shaders_path() / 'lit_blinn_phong_debug.vs',
            shaders_path() / 'lit_blinn_phong_debug.fs')
    else:
        OpenGLShaderLib().build('mesh_shader',
            SHADERS_PATH / 'opengl' / 'lit_blinn_phong.vs',
            SHADERS_PATH / 'opengl' / 'lit_blinn_phong.fs')

    if args.figure_mode:
        _figmode.apply_background()
        OpenGLMaterialLib().build('M_Sphere', MaterialData(
            'mesh_shader', ['white_texture'],
            _figmode.SURFACE_COLOR, _figmode.GLOSSINESS))
    else:
        OpenGLMaterialLib().build('M_Sphere', MaterialData(
            'mesh_shader', ['white_texture'], glm.vec4(0.3, 0.5, 0.8, 1.0), 1.0))

    print(f"Generating tetrahedral mesh: {mesh_file}.obj ...")
    tet_mesh = build_tetrahedral(
        f'{mesh_name}_tet',
        models_path() / f'{mesh_file}.obj',
        target_faces=target_faces,
        tet_scale=args.tet_scale,
    )
    print(f"  Vertices:   {len(tet_mesh.vertices):,}")
    print(f"  Tetrahedra: {len(tet_mesh.tetrahedra):,}")

    # Run log: the mesh and the full configuration, so no figure from this
    # session can later be detached from the mesh and build that produced it.
    _bench.record_event('mesh', name=mesh_name, obj=f'{mesh_file}.obj',
                        target_faces=target_faces,
                        tet_scale=float(args.tet_scale),
                        n_verts=int(len(tet_mesh.vertices)),
                        n_tets=int(len(tet_mesh.tetrahedra)))
    # Recorded as supplied, uncast: argparse has already typed these, and
    # several of them default to None meaning "take the library default", so
    # coercing here would both crash and hide which values were actually
    # chosen on the command line. What the solver ends up realising is
    # recorded separately, by the simulation system, once it exists.
    _bench.record_params(
        vsync=args.vsync,
        profile_kernels=args.profile_kernels,
        time_step=args.time_step,
        cg_iters=args.cg_iters,
        young_modulus_requested=args.young_modulus,
        poisson_ratio_requested=args.poisson_ratio,
        volumetric=args.volumetric,
        corotational_tangent=args.corotational_tangent,
        tangent_psd=args.tangent_psd,
        island_reconnect=args.island_reconnect,
        adaptive_substeps=args.adaptive_substeps,
        v_max=args.v_max,
        seed=args.seed,
        auto_cut=args.auto_cut,
        blade_speed=0.5,
        sliver_vol_threshold=1e-5,
        note=('a requested value of null means the library default was used; '
              'see the realised_material event for what was simulated'),
    )

    print("Extracting surface faces...")
    surface_indices = _extract_boundary_faces(tet_mesh.tetrahedra, tet_mesh.vertices)
    initial_normals = _compute_normals(tet_mesh.vertices, surface_indices)
    texcoords       = np.zeros((len(tet_mesh.vertices), 2), dtype=np.float32)
    _base_color = (_figmode.FACE_OUTER if args.figure_mode else [0.3, 0.5, 0.8])
    initial_colors  = np.tile(_base_color, (len(tet_mesh.vertices), 1)).astype(np.float32)
    print(f"  Surface triangles: {len(surface_indices):,}")
    print("=" * 50)

    scene.add_component(root, TransformComponent(glm.vec3(0, 0, 0), glm.vec3(0, 0, 0), glm.vec3(1, 1, 1)))
    scene.add_component(root, InfoComponent('root'))
    scene.add_component(root, LinkComponent(None))

    scene.add_component(sphere, InfoComponent('sphere'))
    scene.add_component(sphere, TransformComponent(glm.vec3(0, 0, 0), glm.vec3(0, 0, 0), glm.vec3(1, 1, 1)))
    scene.add_component(sphere, LinkComponent(root))
    scene.add_component(sphere, StaticMeshComponent(
        'sphere_surface',
        attributes=([tet_mesh.vertices.copy(), initial_normals, texcoords, initial_colors]
                    if args.debug_colors else
                    [tet_mesh.vertices.copy(), initial_normals, texcoords]),
        indices=surface_indices,
    ))
    scene.add_component(sphere, MaterialComponent('M_Sphere'))

    # FEM-specific params merged into the standard params dict.
    # TaichiSimulationComponent passes the whole dict to method.initialize();
    # FEMMethod reads only its keys (young_modulus, poisson_ratio, density, cg_iters).
    taichi_comp = TaichiSimulationComponent(
        tet_mesh,
        time_step             = args.time_step,
        substeps              = 1,       # no substeps needed for implicit FEM
        stiffness             = 200.0,   # cutting spring stiffness
        damping               = 2.0,
        total_mass            = 100.0,
        gravity               = [0.0, 0.0, 0.0],
        opening_speed         = args.opening_speed,
        poke_speed            = 2.0,
        v_max                 = args.v_max,
        spring_damping        = 0.0,
        blade_travel_dir      = blade_dir.tolist(),
        blade_speed           = 0.5,
        blade_dt_clamp        = args.blade_dt_clamp,
        split_disc_verts      = True,
        opening_ramp_frames   = args.opening_ramp_frames,
        method_instance       = FEMMethod(cg_iters=args.cg_iters, sliver_vol_threshold=1e-5,
                                          progressive_cut=True,
                                          # --resident-sliver-bake: keep slivers
                                          # resident across a bake (watertight
                                          # surface) vs. legacy carried-surface.
                                          resident_sliver_bake=args.resident_sliver_bake,
                                          bake_add_replacement_faces=not args.no_bake_replacement,
                                          resident_carry_clean_surface=not args.resident_legacy_surf,
                                          # Set True to render dropped faces in
                                          # classification colors for pick-based
                                          # inspection (magenta = pure-orig,
                                          # cyan = collar-recon, orange = phantom-collar).
                                          debug_show_dropped=args.debug_show_dropped,
                                          trace_orphan_id=args.trace_orphan,
                                          flat_old_wound=args.flat_old_wound,
                                          needle_normal_fix=args.needle_normal_fix,
                                          min_active_tets=(2 if args.hinge_fix else 1),
                                          island_reattach=not args.no_island_reattach),
    )
    taichi_comp.stiffness = 200.0   # reused as cutting spring k

    # FEM material params. These reach FEMMethod.initialize() through
    # extra_params, which the system merges into the dict it builds. Before
    # that passthrough existed the material could only ever be the defaults
    # in simulation_method.py, whatever was asked for here.
    _material = {
        'poisson_ratio': args.poisson_ratio,
        'volumetric':    args.volumetric,
        'corotational_tangent': args.corotational_tangent,
        'tangent_psd':       args.tangent_psd,
        'cut_vertex_gate':   args.cut_vertex_gate,
        'snap_tol':          args.snap_tol,
        'snap_move':         args.snap_move,
        'island_reconnect':  args.island_reconnect,
        'adaptive_substeps': args.adaptive_substeps,
        'osc_threshold':     args.osc_threshold,
        'osc_hold_frames':   args.osc_hold_frames,
    }
    if args.young_modulus is not None:
        _material['young_modulus'] = args.young_modulus
    taichi_comp.extra_params = _material

    taichi_comp.cut_plane_origin  = origin.tolist()
    taichi_comp.cut_plane_normal  = normal.tolist()
    taichi_comp.hide_wound_faces  = False
    taichi_comp.use_culling       = args.culling
    taichi_comp._drag_mode        = args.drag_mode
    taichi_comp._drag_accel       = args.drag_accel
    taichi_comp._drag_max_accel   = args.drag_max_accel
    # taichi_comp.use_culling       = False

    # Multi-cut helper: pressing R regenerates a random cut plane.
    # Call it once here so subsequent B-presses can retry with new planes.
    def _regen_plane():
        _n, _o, _bd = _random_cut_plane(rng)
        taichi_comp.cut_plane_origin = _o.tolist()
        taichi_comp.cut_plane_normal = _n.tolist()
        taichi_comp.blade_travel_dir = _bd.tolist()
    taichi_comp.randomize_cut_plane_cb = _regen_plane

    # Automatic cut driver (explosion repro harness). Angles use `rng` (--seed,
    # unchanged) via _regen_plane; timing uses a SEPARATE seeded rng so bumping
    # --timing-seed explores different pre-cut physics states. The cut count
    # and max delay were constants; they are now --auto-cut-num and
    # --auto-cut-max-delay, with the same defaults.
    NUM_CUTS = int(args.auto_cut_num)
    DELAY_MAX_FRAMES = int(args.auto_cut_max_delay)
    taichi_comp.auto_cut_enabled   = args.auto_cut
    taichi_comp.auto_cut_rng       = np.random.default_rng(args.timing_seed)
    taichi_comp.auto_cut_num       = NUM_CUTS
    taichi_comp.auto_cut_max_delay = DELAY_MAX_FRAMES
    if args.auto_cut:
        print(f"[AutoCut] enabled: {NUM_CUTS} cuts, angle-seed={args.seed}, "
              f"timing-seed={args.timing_seed}, max-delay={DELAY_MAX_FRAMES} frames")

    scene.add_component(sphere, taichi_comp)

    if args.figure_mode:
        # Key and fill. The stock ambient coefficient is 0.1, so a single
        # light leaves every face turned away from it at 7.5 per cent of the
        # material colour, which prints as black. The fill raises that floor
        # using the rig the shader already supports.
        for _i, (_pos, _col, _amt) in enumerate(_figmode.light_rig()):
            _l = light if _i == 0 else scene.enroll_entity()
            scene.add_component(_l, InfoComponent('light%d' % _i))
            scene.add_component(_l, TransformComponent(
                _pos, glm.vec3(0, 0, 0), glm.vec3(1, 1, 1)))
            scene.add_component(_l, LinkComponent(root))
            scene.add_component(_l, LightComponent(_col, _amt))
    else:
        scene.add_component(light, InfoComponent('light'))
        scene.add_component(light, TransformComponent(glm.vec3(0, 5, 0), glm.vec3(0, 0, 0), glm.vec3(1, 1, 1)))
        scene.add_component(light, LinkComponent(root))
        scene.add_component(light, LightComponent(glm.vec3(1.0, 1.0, 1.0), 0.75))

    scene.add_component(camera, InfoComponent('camera'))
    _cam_pos = glm.vec3(0, 0, 5)
    if args.frame_camera:
        # Distance that fits the bounding sphere in the vertical field of view,
        # with a margin so the mesh does not touch the frame edge.
        _v = np.asarray(tet_mesh.vertices, dtype=np.float64)
        _lo, _hi = _v.min(axis=0), _v.max(axis=0)
        _centre = 0.5 * (_lo + _hi)
        _radius = 0.5 * float(np.linalg.norm(_hi - _lo))
        _fov_rad = np.radians(45.0)
        # 1.35 left the mesh filling only ~8% of the frame; the vertical
        # field of view is the binding one, so a small margin suffices.
        _dist = (_radius / np.tan(0.5 * _fov_rad)) * 1.05
        _cam_pos = glm.vec3(float(_centre[0]), float(_centre[1]),
                            float(_centre[2] + _dist))
        print(f"[Camera] framing mesh: centre=({_centre[0]:.2f}, "
              f"{_centre[1]:.2f}, {_centre[2]:.2f}) radius={_radius:.2f} "
              f"-> distance={_dist:.2f}")
    scene.add_component(camera, TransformComponent(_cam_pos, glm.vec3(0, 0, 0), glm.vec3(1, 1, 1)))
    scene.add_component(camera, LinkComponent(root))
    scene.add_component(camera, CameraComponent(45, 1.778, 0.1, 1000, 1.2, CameraComponent.Type.PERSPECTIVE))
    scene.add_component(camera, CameraControllerComponent())

    scene.register_system(TransformSystem([TransformComponent]))
    scene.register_system(LinkSystem([LinkComponent, TransformComponent]))
    scene.register_system(CameraSystem([CameraComponent, TransformComponent]))
    scene.register_system(LightSystem([LightComponent, TransformComponent]))
    scene.register_system(TaichiSimulationSystem([TaichiSimulationComponent, StaticMeshComponent]))
    if args.figure_mode:
        scene.register_system(_figmode.FigureRenderingSystem(
            [StaticMeshComponent, MaterialComponent, TransformComponent],
            edges=args.figure_edges))
    else:
        scene.register_system(OpenGLStaticMeshRenderingSystem([StaticMeshComponent, MaterialComponent, TransformComponent]))
    scene.register_system(TetCutCameraControllerSystem([CameraControllerComponent, CameraComponent, TransformComponent]))

    SceneManager().add_scene(scene)

    print("Starting FEM simulation.  Press B to cut.  Close window to exit.")
    Application().start()


if __name__ == "__main__":
    main()
