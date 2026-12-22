"""
Capture the thesis figures that need the application running.

Three figures cannot be drawn or plotted: they are pictures of the simulator
doing something.

(A fourth, a before/after pair for the wound-shading artefact, was dropped:
capturing both halves and comparing them pixel by pixel gave 99.87% identical
images, because the artefact is not visible from a whole-mesh view. The claim
it illustrated is carried by measurement instead, and the
--no-needle-normal-fix flag is kept so it stays checkable.) This harness runs the interactive example, drives the cuts
automatically, and saves a PNG at each moment a figure needs, so the result is
reproducible rather than depending on catching the right frame by hand.

    python tools/capture_figures.py --list
    python tools/capture_figures.py progressive
    python tools/capture_figures.py multicut
    python tools/capture_figures.py failures        # several runs, see below
    python tools/capture_figures.py all

Images land in tools/captures/ by default, named after the figure and the
moment, e.g. fig5_progressive_02_halfway.png.

HOW IT WORKS, and what to do when it misbehaves
-----------------------------------------------
pyGandalf's main loop is a closure inside Application.start(), so there is no
hook to register. Rather than modify pyGandalf -- which has to stay untouched,
since the whole point of tetcut is to be an extension -- this script wraps
Application.end_frame from the outside. That runs after the renderer has drawn
and before glfw swaps buffers, which is exactly when the back buffer holds the
finished frame, so glReadPixels there gets a clean image.

The window must stay visible and unobscured. Reading the back buffer of a
double-buffered window is reliable, but a window that is minimised or fully
covered may not be rendered at all by the driver. Do not minimise it, and do
not put another window on top.

The window also must not be resized mid-run, because the capture size is taken
once at the first frame.

Each mode prints what it is waiting for, so if nothing is being captured you
can see which condition never became true.
"""
import argparse
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
EXAMPLE = HERE.parent / 'examples' / 'fem_cut.py'
DEFAULT_OUT = HERE / 'captures'
_DEBUG_COLORS = [False]   # set from the command line in main()
_STYLE_FLAGS = []         # forwarded to the example verbatim; see main()

# Each entry: (figure number, shot name, extra flags, what the shot is for).
# "failures" is several separate runs because each needs a different fix
# disabled, and a fix cannot be toggled mid-run.
# Figure 10 is a controlled A/B, not a gallery. Each entry is one run; the
# ONLY difference between them is the flag, so the pair isolates one variable.
#
# A four-panel gallery was attempted first and abandoned on measurement: of the
# other artefacts, disabling island reattachment and reverting the bake path
# gave images 99.19% identical to each other, and the first had exactly the
# same mesh pixel count and topmost row as a run with no flags at all. Those
# failures are real -- Chapter 7 documents them -- but they are not visible
# from a whole-mesh view after three cuts, and a panel nobody can read is
# worse than no panel.
FAILURE_RUNS = [
    ('a_constraint-off', [],
     'Control. The delivered configuration: under-determined vertices are NOT '
     'constrained. Three cuts, settled. Should be cleanly cut with nothing '
     'stretched.'),
    ('b_constraint-on', ['--hinge-fix'],
     'The WITHDRAWN fix re-enabled. Constraining vertices that still own an '
     'active element pumps that element\'s unbalanced force into its '
     'neighbours every frame; over a long settle a cluster drifts far enough '
     'to stretch its inert faces off the top of the frame (Section 7.4).'),
]

MODES = {
    'progressive': 'Figure 5: four frames across one cut, from before the '
                   'blade enters to fully separated.',
    'multicut':    'Figure 6: the mesh after each of three successive cuts.',
    'failures':    'Figure 10: controlled A/B of the withdrawn under-determined-'
                   'vertex constraint. Runs the example %d times, identical '
                   'except for that one flag. Slow: minutes per run.' % len(FAILURE_RUNS),
}


def build_env(out_dir, mode, shot_prefix):
    env = os.environ.copy()
    # The capture hook is installed by sitecustomize-style injection through
    # PYTHONSTARTUP-free means: we pass configuration by environment and import
    # the hook from the example process via -c. See run().
    env['TETCUT_CAPTURE_DIR'] = str(out_dir)
    env['TETCUT_CAPTURE_MODE'] = mode
    env['TETCUT_CAPTURE_PREFIX'] = shot_prefix
    # tetcut is installed, but the example is run by path; make sure the
    # repository root is importable so `tools.capture_hook` resolves.
    env['PYTHONPATH'] = str(HERE.parent) + os.pathsep + env.get('PYTHONPATH', '')
    return env


def run(mode, extra_flags, out_dir, mesh, shot_prefix, cuts):
    """Run the example once with the capture hook installed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # -c imports the hook (which patches Application.end_frame) and then execs
    # the example, so the example itself needs no capture code in it.
    boot = (
        'import runpy, sys; '
        'import tools.capture_hook as h; h.install(); '
        'sys.argv[0] = r"%s"; '
        'runpy.run_path(r"%s", run_name="__main__")'
    ) % (EXAMPLE, EXAMPLE)

    cmd = ([sys.executable, '-c', boot,
            '--mesh', mesh, '--auto-cut', '--frame-camera']
           + list(extra_flags) + list(_STYLE_FLAGS))
    if os.environ.get('TETCUT_CAPTURE_DEBUG_COLORS'):
        cmd.append('--debug-colors')
    env = build_env(out_dir, mode, shot_prefix)
    env['TETCUT_CAPTURE_CUTS'] = str(cuts)
    if _DEBUG_COLORS[0]:
        env['TETCUT_CAPTURE_DEBUG_COLORS'] = '1'

    print('\n' + '=' * 72)
    print('RUN: %s   flags: %s' % (shot_prefix, ' '.join(extra_flags) or '(none)'))
    print('=' * 72)
    print('  ' + ' '.join(cmd[:3]) + ' ... ' + ' '.join(cmd[3:]))
    print('  capturing to %s' % out_dir)
    print('  Leave the window visible and do not resize it. It closes itself')
    print('  when the last shot for this run has been taken.\n', flush=True)
    return subprocess.call(cmd, cwd=str(HERE.parent), env=env)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', nargs='?', default=None,
                    choices=sorted(MODES) + ['all'],
                    help='which figure to capture')
    ap.add_argument('--list', action='store_true',
                    help='describe each mode and exit')
    ap.add_argument('--out', default=str(DEFAULT_OUT),
                    help='directory for the PNGs (default tools/captures)')
    ap.add_argument('--mesh', default='_bunny_jacobson',
                    help='mesh to cut (default _bunny_jacobson)')
    ap.add_argument('--debug-colors', action='store_true',
                    help='paint faces by category; useful for the '
                         'failure gallery, wrong for the others')
    ap.add_argument('--figure-mode', action='store_true',
                    help='capture with the document styling: light '
                         'background, two-light rig, matte material. What '
                         'the figures in a write-up should use; the '
                         'interactive defaults print badly.')
    ap.add_argument('--edges', action='store_true',
                    help='with --figure-mode, overlay the surface triangle '
                         'edges. Off by default: at these element counts the '
                         'edges close up into a haze at print size.')
    args = ap.parse_args()
    _DEBUG_COLORS[0] = bool(args.debug_colors)
    del _STYLE_FLAGS[:]
    if args.figure_mode:
        _STYLE_FLAGS.append('--figure-mode')
        if not args.edges:
            _STYLE_FLAGS.append('--no-figure-edges')

    if args.list or not args.mode:
        print(__doc__)
        print('Modes:')
        for k in sorted(MODES):
            print('  %-12s %s' % (k, MODES[k]))
        print('\nFigure 10 runs these, one at a time:')
        for name, flags, why in FAILURE_RUNS:
            print('  %-16s %-26s %s' % (name, ' '.join(flags), why))
        return 0

    out = pathlib.Path(args.out)
    modes = sorted(MODES) if args.mode == 'all' else [args.mode]
    rc = 0

    for m in modes:
        if m == 'failures':
            for name, flags, _why in FAILURE_RUNS:
                rc |= run('failures', flags, out, args.mesh,
                          'fig10_%s' % name, cuts=3)
        elif m == 'progressive':
            rc |= run('progressive', [], out, args.mesh,
                      'fig5_progressive', cuts=1)
        elif m == 'multicut':
            rc |= run('multicut', [], out, args.mesh,
                      'fig6_multicut', cuts=3)

    print('\nDone. Images in %s' % out)
    print('Review them before using: a capture is only as good as the camera')
    print('angle, and this harness does not choose one for you.')
    return rc


if __name__ == '__main__':
    sys.exit(main())
