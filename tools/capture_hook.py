"""
Frame capture hook. Installed by tools/capture_figures.py; not useful alone.

Wraps ``Application.end_frame`` from outside, which runs after the renderer has
drawn and before glfw swaps buffers, so the back buffer holds the finished
frame and ``glReadPixels`` returns a clean image. pyGandalf is not modified.

Two things here are less obvious than they look, and both cost a wasted capture
run before they were understood.

**The blade is paced by this hook, not by wall-clock time.** The simulator
advances the cut with ``blade_travel += blade_speed * dt``, where ``dt`` is the
real frame time. The frame that performs cut setup takes over a second, so the
blade jumps most of the way across the mesh in a single step and there are no
intermediate frames to photograph. For capture the hook zeroes ``blade_speed``
and advances ``blade_travel`` by a fixed fraction of the sweep each frame, so
the sweep always takes ``PACE_FRAMES`` frames regardless of how slow a frame
was. This changes only the pacing of the cut, not its path or its result.

**A cut is finished when the blade stops, not when the cut index changes.**
``method._cut_index`` is incremented at cut SETUP, so it reports cuts started.
Completion is detected here as the falling edge of ``blade_is_active``.

Configuration arrives by environment variable, because the example is started
as a subprocess:

    TETCUT_CAPTURE_DIR      where to write PNGs
    TETCUT_CAPTURE_MODE     progressive | multicut | failures
    TETCUT_CAPTURE_PREFIX   filename prefix, e.g. fig5_progressive
    TETCUT_CAPTURE_CUTS     how many cuts this run should wait for
"""
import os
import pathlib

import numpy as np

WARMUP_FRAMES = 10     # let the scene render before any shot; must be shorter
                       # than the delay before the first automatic cut
PACE_FRAMES = 150      # frames the hook stretches each blade sweep over
SETTLE_FRAMES = 90     # frames after a cut finishes before it counts as settled
FAILURE_SETTLE = 900   # much longer: drift artefacts (a dragged island, a
                       # severed piece) accumulate under a small steady force
                       # and are invisible after only a few seconds

_STATE = {
    'dir': None, 'mode': None, 'prefix': None, 'cuts': 1,
    'shots': [],           # [(name, predicate, taken?)]
    'frame': 0,
    'size': None,
    'finished': 0,         # cuts whose blade has STOPPED
    'was_active': False,
    'settle': 0,
    'span': None,          # travel distance of the current sweep
    'range': None,         # (lo, hi) of the sweep, frozen per cut
    'paced': False,
    'missed': [],
    'capped': False,
    'done': False,
    'comp': None,
}


def _component():
    """The live component, recorded when it was constructed. Deliberately not
    found by searching the scene: pyGandalf has no "every component of this
    type" accessor and its storage layout is an internal detail."""
    return _STATE.get('comp')


def _travel_range(comp):
    """(lo, hi) travel distances spanned by the WHOLE current cut, or None.

    Taken from the element split schedule, which is built once at cut setup
    and covers every crossing element, so it describes the entire sweep and
    does not move. Cached for the duration of a sweep, so the denominator is
    fixed; a moving denominator made reported progress wobble.

    The two obvious-looking alternatives are both wrong, and each cost a
    broken capture run:

    * ``_wound_faces_by_dist`` holds only the faces revealed SO FAR, so early
      in a cut its range is nearly degenerate. It gave a span of 0.039 on the
      bunny, which made "25% of the sweep" a sliver of the real cut and made
      the paced increment so small that the blade appeared frozen.
    * ``_seam_pairs`` is EMPTY at setup in the progressive path, which is
      precisely why the simulator itself falls back to the split schedule when
      deciding where to start the blade.
    """
    cached = _STATE.get('range')
    if cached is not None:
        return cached

    rng = None
    try:
        m = getattr(comp, 'method', None)
        sched = getattr(m, '_split_schedule', None)
        mask = getattr(m, '_crossing_mask', None)
        if sched is not None and mask is not None and bool(mask.any()):
            d = sched[mask]
            rng = (float(d.min()), float(d.max()))
    except Exception:
        rng = None

    if rng is None:
        try:
            pairs = getattr(comp, '_seam_pairs', None)
            if pairs:
                ds = [float(p['travel_dist']) for p in pairs]
                rng = (min(ds), max(ds))
        except Exception:
            rng = None

    if rng is not None and rng[1] - rng[0] > 1e-9:
        _STATE['range'] = rng
    return rng


def _progress(comp):
    """Fraction of the current blade sweep completed, 0.0 to 1.0.

    Normalised over the FULL range. ``blade_travel`` starts at
    ``min(travel_dist) - 1e-3`` and the distances are signed projections along
    the blade direction, so they are often all negative; dividing by the
    maximum alone gives a ratio of two negatives, which for a range of -10 to
    -2 reads 5.0 on the first frame and clamps to "complete".
    """
    rng = _travel_range(comp)
    if rng is None:
        return 0.0
    lo, hi = rng
    span = hi - lo
    if span <= 1e-12:
        return 1.0
    try:
        return max(0.0, min(1.0, (float(comp.blade_travel) - lo) / span))
    except Exception:
        return 0.0


def _build_shots(mode):
    """(name, predicate) pairs, checked in order; each fires once."""

    if mode == 'progressive':
        return [
            ('01_before',    lambda c: not c.blade_is_active
                                       and _STATE['finished'] == 0),
            ('02_quarter',   lambda c: c.blade_is_active and _progress(c) >= 0.25),
            ('03_half',      lambda c: c.blade_is_active and _progress(c) >= 0.55),
            ('04_separated', lambda c: _STATE['finished'] >= 1
                                       and _STATE['settle'] > SETTLE_FRAMES),
        ]

    if mode == 'multicut':
        return [
            ('%02d_after_cut%d' % (n, n),
             (lambda k: (lambda c: _STATE['finished'] >= k
                         and _STATE['settle'] > SETTLE_FRAMES))(n))
            for n in (1, 2, 3)
        ]

    # failures: the artefacts were originally seen at the THIRD cut, and the
    # drift ones need a long settle before the displacement is visible.
    return [
        ('01_artefact', lambda c: _STATE['finished'] >= 3
                                  and _STATE['settle'] > FAILURE_SETTLE),
    ]


def _hold_auto_cut(comp):
    """Delay the next automatic cut until the current one has been settled and
    photographed.

    The example schedules the next cut a random 0 to ``auto_cut_max_delay``
    frames after the previous one finishes, and that maximum is 40. A shot
    that waits ``SETTLE_FRAMES`` (90) for the mesh to settle would therefore
    never fire before the next cut started, and every per-cut shot in the
    multi-cut figure would be recorded as missed.

    Rather than change the example's schedule, hold its countdown: while a cut
    has finished and its settling window is still open, keep the wait counter
    from reaching zero. This only postpones the next cut; it does not alter
    what any cut does.
    """
    st = _STATE
    if st['finished'] < 1 or getattr(comp, 'blade_is_active', False):
        return
    limit = (FAILURE_SETTLE if _STATE['mode'] == 'failures'
             else SETTLE_FRAMES) + 30
    if st['settle'] > limit:
        return                      # window has closed; let the next cut go
    if any(not taken for _n, _p, taken in st['shots']):
        try:
            if getattr(comp, '_auto_phase', None) == 'wait':
                comp._auto_wait = max(int(getattr(comp, '_auto_wait', 0)), 2)
        except Exception:
            pass


def _pace_blade(comp):
    """Advance the blade a fixed fraction of its sweep per frame.

    Takes over from wall-clock pacing, which is unusable for capture because
    the cut-setup frame is over a second long and the blade would cross most
    of the mesh in it.
    """
    st = _STATE
    if not getattr(comp, 'blade_is_active', False):
        st['span'] = None
        st['paced'] = False
        st['range'] = None          # next cut measures its own sweep
        return

    if not st['paced']:
        rng = _travel_range(comp)
        if rng is None:
            return
        st['span'] = rng[1] - rng[0]
        st['paced'] = True
        try:
            comp.blade_speed = 0.0        # stop wall-clock advancement
        except Exception:
            pass
        print('[capture] pacing this sweep over %d frames (span %.3f). '
              'On a large mesh this takes a minute or two and the early '
              'frames change little -- it is not stuck.'
              % (PACE_FRAMES, st['span']), flush=True)

    if st['span']:
        try:
            comp.blade_travel += st['span'] / float(PACE_FRAMES)
        except Exception:
            pass


def _grab(path):
    from OpenGL import GL
    w, h = _STATE['size'] or (1280, 720)
    GL.glReadBuffer(GL.GL_BACK)
    GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
    raw = GL.glReadPixels(0, 0, w, h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
    img = np.flipud(np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3))
    try:
        from PIL import Image
        Image.fromarray(img).save(path)
    except ImportError:
        path = pathlib.Path(str(path).replace('.png', '.ppm'))
        with open(path, 'wb') as f:
            f.write(b'P6\n%d %d\n255\n' % (w, h))
            f.write(img.tobytes())
    return path


def _tick(self):
    st = _STATE
    st['frame'] += 1
    if st['done'] or st['frame'] < WARMUP_FRAMES:
        return

    comp = _component()
    if comp is None:
        if st['frame'] % 120 == 0:
            print('[capture] waiting for the simulation component...', flush=True)
        return

    if not st['capped']:
        st['capped'] = True
        try:
            want, have = int(st['cuts']), int(getattr(comp, 'auto_cut_num', 1))
            if have > want:
                comp.auto_cut_num = want
                print('[capture] limiting this run to %d cut(s) (was %d)'
                      % (want, have), flush=True)
        except Exception:
            pass

    if st['size'] is None:
        try:
            from pyGandalf.core.application import Application
            win = Application().get_window()
            st['size'] = (int(win.width), int(win.height))
        except Exception:
            st['size'] = (1280, 720)
        print('[capture] window %dx%d' % st['size'], flush=True)

    # A cut is finished when the blade STOPS. method._cut_index counts cuts
    # STARTED -- it is incremented at setup -- so it cannot be used here.
    active = bool(getattr(comp, 'blade_is_active', False))
    if st['was_active'] and not active:
        st['finished'] += 1
        st['settle'] = 0
        print('[capture] cut %d finished, settling' % st['finished'], flush=True)
    elif not active:
        st['settle'] += 1
    st['was_active'] = active

    if active and st['frame'] % 30 == 0:
        print('[capture] sweeping: %.0f%%' % (100 * _progress(comp)), flush=True)

    for i, (name, pred, taken) in enumerate(st['shots']):
        if taken:
            continue
        try:
            ready = bool(pred(comp))
        except Exception:
            ready = False
        if not ready:
            # A moment that has already passed must not block the rest.
            later_due = False
            for _n2, p2, t2 in st['shots'][i + 1:]:
                if t2:
                    continue
                try:
                    later_due = bool(p2(comp))
                except Exception:
                    later_due = False
                if later_due:
                    break
            if not later_due:
                break
            st['shots'][i] = (name, pred, True)
            st['missed'].append(name)
            print('[capture] MISSED %s (its moment had passed); continuing'
                  % name, flush=True)
            continue
        written = _grab(pathlib.Path(st['dir']) / ('%s_%s.png' % (st['prefix'], name)))
        st['shots'][i] = (name, pred, True)
        print('[capture] %s  (cuts finished %d, sweep %.0f%%, frame %d)'
              % (written.name, st['finished'], 100 * _progress(comp), st['frame']),
              flush=True)
        break

    _pace_blade(comp)
    _hold_auto_cut(comp)

    if all(t for _n, _p, t in st['shots']):
        st['done'] = True
        taken = len(st['shots']) - len(st['missed'])
        print('[capture] %d/%d shots taken; closing'
              % (taken, len(st['shots'])), flush=True)
        if st['missed']:
            print('[capture] MISSED: %s -- rerun, or adjust the predicate in '
                  '_build_shots' % ', '.join(st['missed']), flush=True)
        try:
            import glfw
            from pyGandalf.core.application import Application
            w = Application().get_window()
            glfw.set_window_should_close(
                getattr(w, 'handle', None) or w.get_handle(), True)
        except Exception:
            pass


def install():
    """Patch Application.end_frame, and have the component record itself."""
    from pyGandalf.core.application import Application
    from tetcut.render.simulation_system import TaichiSimulationComponent

    _STATE['dir'] = os.environ.get('TETCUT_CAPTURE_DIR', '.')
    _STATE['mode'] = os.environ.get('TETCUT_CAPTURE_MODE', 'progressive')
    _STATE['prefix'] = os.environ.get('TETCUT_CAPTURE_PREFIX', 'capture')
    _STATE['cuts'] = int(os.environ.get('TETCUT_CAPTURE_CUTS', '1'))
    _STATE['shots'] = [(n, p, False) for n, p in _build_shots(_STATE['mode'])]
    pathlib.Path(_STATE['dir']).mkdir(parents=True, exist_ok=True)

    comp_init = TaichiSimulationComponent.__init__

    def recording_init(self, *a, **kw):
        comp_init(self, *a, **kw)
        _STATE['comp'] = self
        # auto_cut_num is assigned by the example AFTER this returns, so the
        # cap is applied from the frame loop instead.

    TaichiSimulationComponent.__init__ = recording_init

    original = Application.end_frame

    def end_frame(self, *a, **kw):
        out = original(self, *a, **kw)
        try:
            _tick(self)
        except Exception as exc:              # never kill the run
            print('[capture] error: %r' % (exc,), flush=True)
        return out

    Application.end_frame = end_frame
    print('[capture] hook installed: mode=%s prefix=%s shots=%s'
          % (_STATE['mode'], _STATE['prefix'],
             ', '.join(n for n, _p, _t in _STATE['shots'])), flush=True)
