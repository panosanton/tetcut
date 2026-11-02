"""
Frame capture hook. Installed by tools/capture_figures.py; not useful alone.

Wraps ``Application.end_frame`` from outside, which runs after the renderer has
drawn and before glfw swaps buffers, so the back buffer holds the finished
frame and ``glReadPixels`` returns a clean image. pyGandalf itself is not
modified.

Configuration arrives by environment variable, because the example is started
as a subprocess:

    TETCUT_CAPTURE_DIR      where to write PNGs
    TETCUT_CAPTURE_MODE     progressive | multicut | shading | failures
    TETCUT_CAPTURE_PREFIX   filename prefix, e.g. fig5_progressive
    TETCUT_CAPTURE_CUTS     how many cuts this run should wait for
"""
import os
import pathlib

import numpy as np

WARMUP_FRAMES = 10      # let the scene render before any shot;
                        # must be shorter than the delay before
                        # the first automatic cut

_STATE = {
    'dir': None, 'mode': None, 'prefix': None, 'cuts': 1,
    'shots': [],          # [(name, predicate, taken?)]
    'frame': 0,
    'size': None,
    'last_cut_index': 0,
    'settle': 0,
    'done': False,
    'missed': [],
    'capped': False,
}


# ----------------------------------------------------------------------
# finding the simulation component
# ----------------------------------------------------------------------

def _component():
    """The live TaichiSimulationComponent, recorded when it was constructed.

    Deliberately not found by searching the scene: pyGandalf's component
    storage is keyed by entity and has no "give me every component of this
    type" accessor, and the shape of that storage is an internal detail. The
    component records itself instead, which cannot drift.
    """
    return _STATE.get('comp')


def _progress(comp):
    """Fraction of the current cut's blade travel completed, 0.0 to 1.0."""
    try:
        wfd = getattr(comp, '_wound_faces_by_dist', None)
        if not wfd:
            return 0.0
        total = float(wfd[-1][0])
        if total <= 0.0:
            return 1.0
        return min(1.0, float(comp.blade_travel) / total)
    except Exception:
        return 0.0


def _cut_index(comp):
    return int(getattr(getattr(comp, 'method', None), '_cut_index', 0) or 0)


# ----------------------------------------------------------------------
# shot schedules
# ----------------------------------------------------------------------

def _build_shots(mode):
    """Each shot is (name, predicate(comp) -> bool). Predicates are checked in
    order and each fires once."""

    if mode == 'progressive':
        return [
            ('01_before',   lambda c: not c.blade_is_active and _cut_index(c) == 0),
            ('02_entering', lambda c: c.blade_is_active and _progress(c) >= 0.30),
            ('03_halfway',  lambda c: c.blade_is_active and _progress(c) >= 0.65),
            ('04_separated', lambda c: _cut_index(c) >= 1
                                       and _STATE['settle'] > 90),
        ]

    if mode == 'multicut':
        return [
            ('01_after_cut1', lambda c: _cut_index(c) >= 1 and _STATE['settle'] > 90),
            ('02_after_cut2', lambda c: _cut_index(c) >= 2 and _STATE['settle'] > 90),
            ('03_after_cut3', lambda c: _cut_index(c) >= 3 and _STATE['settle'] > 90),
        ]

    # shading and failures: the artefact lives on the FIRST cut's wound, which
    # only becomes an old wound once the second cut has baked it.
    return [
        ('01_old_wound', lambda c: _cut_index(c) >= 2 and _STATE['settle'] > 120),
    ]


# ----------------------------------------------------------------------
# the capture itself
# ----------------------------------------------------------------------

def _grab(path):
    from OpenGL import GL
    try:
        from pyGandalf.core.application import Application
        win = Application().get_window()
        w, h = int(win.width), int(win.height)
    except Exception:
        w, h = _STATE['size'] or (1280, 720)

    GL.glReadBuffer(GL.GL_BACK)
    GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
    raw = GL.glReadPixels(0, 0, w, h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
    img = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
    img = np.flipud(img)            # OpenGL origin is bottom-left

    try:
        from PIL import Image
        Image.fromarray(img).save(path)
    except ImportError:
        # No Pillow: write a PPM, which any image tool and LaTeX's graphicx
        # (after conversion) can read. Better than losing the capture.
        path = pathlib.Path(str(path).replace('.png', '.ppm'))
        with open(path, 'wb') as f:
            f.write(b'P6\n%d %d\n255\n' % (w, h))
            f.write(img.tobytes())
    return path


def _tick(self):
    st = _STATE
    st['frame'] += 1
    if st['done']:
        return

    if st['frame'] < WARMUP_FRAMES:
        return
    comp = _component()
    if comp is None:
        if st['frame'] % 120 == 0:
            print('[capture] waiting for the simulation component...', flush=True)
        return

    if not st.get('capped'):
        st['capped'] = True
        try:
            want = int(st['cuts'])
            have = int(getattr(comp, 'auto_cut_num', want))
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
            st['size'] = (win.width, win.height)
            print('[capture] window %dx%d' % st['size'], flush=True)
        except Exception:
            st['size'] = (1280, 720)

    # count frames since the last cut completed, so "settled" means something
    ci = _cut_index(comp)
    if ci != st['last_cut_index']:
        st['last_cut_index'] = ci
        st['settle'] = 0
        print('[capture] cut %d complete, settling' % ci, flush=True)
    elif not comp.blade_is_active:
        st['settle'] += 1

    for i, (name, pred, taken) in enumerate(st['shots']):
        if taken:
            continue
        try:
            ready = bool(pred(comp))
        except Exception:
            ready = False
        if not ready:
            # Shots are ordered, but a moment that has already passed must not
            # block the rest: if a LATER shot is already due, record this one
            # as missed and carry on.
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
        path = pathlib.Path(st['dir']) / ('%s_%s.png' % (st['prefix'], name))
        written = _grab(path)
        st['shots'][i] = (name, pred, True)
        print('[capture] %s  (cut %d, blade %.0f%%, frame %d)'
              % (written.name, ci, 100 * _progress(comp), st['frame']),
              flush=True)
        break               # one shot per frame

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
            _w = Application().get_window()
            _h = getattr(_w, 'handle', None) or _w.get_handle()
            glfw.set_window_should_close(_h, True)
        except Exception:
            pass


def install():
    """Patch Application.end_frame to capture after each rendered frame, and
    have the simulation component record itself when it is constructed."""
    from pyGandalf.core.application import Application
    from tetcut.render.simulation_system import TaichiSimulationComponent

    _STATE['cuts'] = int(os.environ.get('TETCUT_CAPTURE_CUTS', '1'))

    comp_init = TaichiSimulationComponent.__init__

    def recording_init(self, *a, **kw):
        comp_init(self, *a, **kw)
        _STATE['comp'] = self
        # auto_cut_num is assigned by the example AFTER this
        # constructor returns, so it is capped in _tick instead.

    TaichiSimulationComponent.__init__ = recording_init

    _STATE['dir'] = os.environ.get('TETCUT_CAPTURE_DIR', '.')
    _STATE['mode'] = os.environ.get('TETCUT_CAPTURE_MODE', 'progressive')
    _STATE['prefix'] = os.environ.get('TETCUT_CAPTURE_PREFIX', 'capture')
    _STATE['cuts'] = int(os.environ.get('TETCUT_CAPTURE_CUTS', '1'))
    _STATE['shots'] = [(n, p, False) for n, p in _build_shots(_STATE['mode'])]

    pathlib.Path(_STATE['dir']).mkdir(parents=True, exist_ok=True)

    original = Application.end_frame

    def end_frame(self, *a, **kw):
        out = original(self, *a, **kw)
        try:
            _tick(self)
        except Exception as exc:                 # never kill the run
            print('[capture] error: %r' % (exc,), flush=True)
        return out

    Application.end_frame = end_frame
    print('[capture] hook installed: mode=%s prefix=%s shots=%s'
          % (_STATE['mode'], _STATE['prefix'],
             ', '.join(n for n, _p, _t in _STATE['shots'])), flush=True)
