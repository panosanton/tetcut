"""
Benchmark instrumentation shared by the interactive tests and the headless
benchmark script.

Three things live here:

  FrameMeter  -- rolling wall-clock frame timer that reports median fps per
                 phase ("idle" before a cut, "cutting" while the blade is
                 sweeping, "settling" afterwards).  Median rather than mean so
                 a single JIT stall or a Windows scheduler hiccup does not
                 dominate the number quoted in the thesis.

  mem_report  -- process RSS via psutil plus per-process GPU memory via
                 nvidia-smi.  nvidia-smi is queried with
                 --query-compute-apps so the number is THIS process's VRAM,
                 not the whole desktop's.

  provenance  -- what produced a number: commit, dirty flag, library versions,
                 GPU, argv. Recorded into the run log so a figure in the
                 thesis can always be traced back to the build that made it,
                 which reading numbers off a terminal never allowed.

All of it is measurement-only: nothing here is imported by the physics path.

Pass `--bench-json <path>` to any entry point that calls `install()` and every
number below lands in that file instead of only in the scrollback.
"""

import json
import os
import subprocess
import sys
import time

import numpy as np


# ---------------------------------------------------------------------------
# Run log
# ---------------------------------------------------------------------------
# Everything worth keeping from an interactive session is appended here, so a
# run can be summarised into one JSON file instead of being scraped back out
# of the terminal. Written on exit when --bench-json <path> is passed.
_EVENTS: list = []
_PHASES: dict = {}
_ACTIVE_METER = None


def _argv_value(flag: str, default=None):
    """Read `--flag value` straight from argv (argparse runs too late for us)."""
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


_JSON_PATH = _argv_value('--bench-json')


def _append_event(payload: dict) -> None:
    """Append one record and persist, so a kill never loses what was measured."""
    _EVENTS.append(payload)
    if _JSON_PATH:
        flush()


# The first parameters below are positional-only (the `/`). That is deliberate:
# a measurement field is very often called `name`, `table`, `columns` or `rows`,
# and with ordinary parameters such a field collides with the function's own
# argument and raises "got multiple values for argument". Positional-only means
# any field name at all can be recorded.
def record_event(_event, /, **fields):
    """Add a named entry to the run log (e.g. cut setup time, mesh sizes)."""
    payload = dict(fields)
    payload['event'] = _event          # the event name always wins
    _append_event(payload)


def record_table(_table, _columns, _rows, /, **meta):
    """
    Record a whole table of measurements, for the sweeps that become thesis
    tables. `_columns` names the fields and `_rows` is a list of row dicts or
    sequences, so the JSON carries the table in the shape it is published in.
    """
    cols = list(_columns)
    norm = []
    for r in _rows:
        norm.append(dict(r) if isinstance(r, dict) else dict(zip(cols, r)))
    payload = dict(meta)
    payload.update({'event': 'table', 'table': _table,
                    'columns': cols, 'rows': norm})
    _append_event(payload)


def _run(cmd: list) -> str | None:
    """Run a command, returning stripped stdout or None."""
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


_PROVENANCE: dict | None = None


def provenance() -> dict:
    """
    Everything needed to attribute a measurement to a build, computed once.

    The commit and the dirty flag are the important ones: several figures in
    the thesis had to be re-derived because it was no longer clear which build
    produced them, and one pair of figures turned out to straddle an
    optimisation.
    """
    global _PROVENANCE
    if _PROVENANCE is not None:
        return _PROVENANCE

    repo = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))            # .../tetcut
    git = ['git', '-C', repo]
    status = _run(git + ['status', '--porcelain'])

    versions = {'python': sys.version.split()[0]}
    for mod in ('taichi', 'numpy', 'scipy', 'trimesh', 'tetgen'):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:                                     # noqa: BLE001
            versions[mod] = None

    gpu = _nvsmi('gpu=name')
    _PROVENANCE = {
        'recorded_utc':  time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'tetcut_commit': _run(git + ['rev-parse', 'HEAD']),
        'tetcut_branch': _run(git + ['rev-parse', '--abbrev-ref', 'HEAD']),
        'tetcut_dirty':  bool(status) if status is not None else None,
        'dirty_files':   status.splitlines() if status else [],
        'argv':          list(sys.argv),
        'cwd':           os.getcwd(),
        'platform':      sys.platform,
        'gpu':           gpu[0] if gpu else None,
        'versions':      versions,
    }
    return _PROVENANCE


def json_path() -> str | None:
    """The --bench-json path, or None when no run log was requested."""
    return _JSON_PATH


def record_params(**params):
    """Record the configuration a run was made with (one event, not merged)."""
    record_event('params', **params)


def _jsonable(o):
    """
    Convert what json cannot take. numpy scalars must become real numbers, not
    strings: a quoted "0.0151" in the log would defeat the point of having the
    log, since every consumer would have to parse it back.
    """
    if isinstance(o, np.generic):
        v = o.item()
        return v
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def flush() -> None:
    """
    Write the run log now, atomically, if --bench-json was passed.

    Called after every event rather than only at exit, so a session that is
    killed, crashes, or has its window closed still leaves a complete file for
    everything that had already been measured.
    """
    if not _JSON_PATH:
        return
    if _ACTIVE_METER is not None:
        _ACTIVE_METER.snapshot()
    payload = {
        'provenance': provenance(),
        'phases':     _PHASES,
        'events':     _EVENTS,
    }
    tmp = _JSON_PATH + '.tmp'
    try:
        d = os.path.dirname(os.path.abspath(_JSON_PATH))
        if d:
            os.makedirs(d, exist_ok=True)
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2, default=_jsonable)
        os.replace(tmp, _JSON_PATH)
    except OSError as e:
        print(f"[Bench] could not write {_JSON_PATH}: {e}", flush=True)


def install(meter=None):
    """
    Turn the run log on if --bench-json was passed, and make sure it is written
    when the process ends however it ends.

    Returns the FrameMeter to feed with `tick(dt, phase)`, or None when no log
    was requested, so a caller can skip its own instrumentation cheaply.
    """
    if not _JSON_PATH:
        return None
    import atexit
    global _ACTIVE_METER
    m = meter if meter is not None else FrameMeter()
    _ACTIVE_METER = m
    m.enable()
    atexit.register(m.summary)
    print(f"[Bench] run log: {_JSON_PATH}", flush=True)
    provenance()
    flush()
    return m


# ---------------------------------------------------------------------------
# Frame timing
# ---------------------------------------------------------------------------
_MAX_SAMPLES = 20000       # cap the per-phase sample list in the JSON
_REFRESH_HZ: float | None = None


def set_refresh_hz(hz) -> None:
    """
    Record the display's refresh rate, so a frame-time distribution can be
    tested against it rather than argued about.
    """
    global _REFRESH_HZ
    try:
        _REFRESH_HZ = float(hz) if hz else None
    except (TypeError, ValueError):
        _REFRESH_HZ = None


def _strided(ms, cap: int) -> list:
    """Every nth sample, so the file holds the shape of the distribution."""
    step = max(1, int(np.ceil(ms.size / cap)))
    return [float(v) for v in ms[::step]]


def _display_lock_check(ms) -> dict | None:
    """
    Is this distribution the display's rather than the simulation's?

    Under vertical sync a frame can only end on a refresh, so frame times pile
    up within a fraction of a millisecond of integer multiples of the refresh
    interval and essentially none fall below one interval. Reports the
    fraction that sit on a multiple and the fraction below a single interval,
    which together say whether an fps figure is a measurement of the renderer
    or of the monitor. Chapter 6 calls a clamped reading meaningless as a
    benchmark; this is how to tell without guessing.
    """
    if _REFRESH_HZ is None or _REFRESH_HZ <= 0 or ms.size == 0:
        return None
    interval = 1000.0 / _REFRESH_HZ
    k = np.maximum(1.0, np.round(ms / interval))
    near = np.abs(ms - k * interval) <= 0.75          # within 0.75 ms of a beat
    return {
        'refresh_hz':          _REFRESH_HZ,
        'interval_ms':         interval,
        'frac_on_a_multiple':  float(near.mean()),
        'frac_below_one':      float((ms < interval - 0.75).mean()),
        'verdict': ('looks vsync-locked; fps measures the display'
                    if near.mean() > 0.8 and (ms < interval - 0.75).mean() < 0.02
                    else 'does not look vsync-locked'),
    }


class FrameMeter:
    """
    Accumulates per-frame wall times and prints a rolling summary.

    Feed it the frame delta every frame via `tick(dt, phase)`.  It prints one
    line per `report_every` seconds with the median / p95 frame time and the
    implied fps for the current phase, and keeps a full per-phase history so a
    final summary can be printed on exit.

    The caller is responsible for passing an honest dt.  With vsync enabled the
    frame time is clamped to the monitor refresh interval and the fps number is
    meaningless as a benchmark -- run with --no-vsync when measuring.
    """

    def __init__(self, report_every: float = 1.0, window: int = 240,
                 warmup_frames: int = 30):
        self.report_every  = report_every
        self.window        = window
        self.warmup_frames = warmup_frames

        self._recent   = []            # (dt, phase) for the rolling window
        self._history  = {}            # phase -> list of dt
        self._parts    = {}            # phase -> stage -> list of seconds
        self._n_frames = 0
        self._t_last   = time.perf_counter()
        self._enabled  = False

    def enable(self):
        self._enabled = True
        self._t_last  = time.perf_counter()

    def tick(self, dt: float, phase: str = 'idle'):
        if not self._enabled:
            return
        self._n_frames += 1
        if self._n_frames <= self.warmup_frames or dt <= 0.0:
            return

        self._recent.append((dt, phase))
        if len(self._recent) > self.window:
            self._recent.pop(0)
        self._history.setdefault(phase, []).append(dt)

        now = time.perf_counter()
        if now - self._t_last >= self.report_every:
            self._t_last = now
            self._print_rolling(phase)

    def tick_parts(self, phase: str, parts: dict):
        """
        Record where a frame's time went, for the phases that have a breakdown.

        `parts` maps a stage name to seconds (blade, sim, readback, normals,
        vbo_upload, gpu_sync, ...). Sampled rather than taken every frame,
        because the caller has to sync the GPU to attribute honestly and that
        is itself a cost. Summarised as medians per phase, so the breakdown
        can be read next to the frame total it decomposes.
        """
        if not self._enabled:
            return
        d = self._parts.setdefault(phase, {})
        for k, v in parts.items():
            try:
                d.setdefault(k, []).append(float(v))
            except (TypeError, ValueError):
                continue

    def snapshot(self) -> dict:
        """Per-phase statistics as they stand now; also fills the run log."""
        out = {}
        for phase, vals in self._history.items():
            a = np.array(vals, dtype=np.float64)
            if a.size == 0:
                continue
            med = float(np.median(a))
            ms = a * 1000.0
            out[phase] = {
                'n_frames':   int(a.size),
                'median_ms':  med * 1000.0,
                'mean_ms':    float(a.mean()) * 1000.0,
                'p95_ms':     float(np.percentile(a, 95)) * 1000.0,
                'min_ms':     float(a.min()) * 1000.0,
                'max_ms':     float(a.max()) * 1000.0,
                'fps_median': 1.0 / med if med > 0 else None,
                'total_s':    float(a.sum()),
                'quantiles_ms': {q: float(np.percentile(ms, q))
                                 for q in (1, 5, 25, 50, 75, 95, 99)},
                'samples_ms': _strided(ms, _MAX_SAMPLES),
                'samples_stride': max(1, int(np.ceil(ms.size / _MAX_SAMPLES))),
                'display_locked': _display_lock_check(ms),
            }
            parts = self._parts.get(phase)
            if parts:
                out[phase]['parts_median_ms'] = {
                    k: float(np.median(np.array(v, dtype=np.float64))) * 1000.0
                    for k, v in parts.items() if v
                }
                out[phase]['parts_n'] = {k: len(v) for k, v in parts.items()}
        _PHASES.clear()
        _PHASES.update(out)
        return out

    def _print_rolling(self, phase: str):
        vals = np.array([d for d, p in self._recent if p == phase], dtype=np.float64)
        if vals.size < 5:
            return
        med = float(np.median(vals))
        p95 = float(np.percentile(vals, 95))
        print(f"[Bench/{phase}] {med*1000:6.2f} ms median  "
              f"({1.0/med:6.1f} fps)   p95 {p95*1000:6.2f} ms   "
              f"n={vals.size}",
              flush=True)

    def summary(self):
        """
        Print a per-phase summary over the whole run, and write the run log to
        --bench-json if that flag was passed.

        Registered with atexit, so it also runs when the window is closed.
        """
        if not self._history:
            return
        print("=" * 70, flush=True)
        print("[Bench] frame-time summary (wall clock, whole run)", flush=True)
        print("=" * 70, flush=True)

        phases = self.snapshot()
        for phase, st in phases.items():
            print(f"  {phase:10s} n={st['n_frames']:5d}  "
                  f"median {st['median_ms']:6.2f} ms "
                  f"({st['fps_median']:6.1f} fps)  "
                  f"mean {st['mean_ms']:6.2f} ms  "
                  f"p95 {st['p95_ms']:6.2f} ms  "
                  f"min {st['min_ms']:6.2f} ms",
                  flush=True)
            for k, v in sorted(st.get('parts_median_ms', {}).items()):
                print(f"    {k:14s} {v:6.2f} ms median", flush=True)

        if _JSON_PATH:
            flush()
            print(f"[Bench] wrote {_JSON_PATH}", flush=True)


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------
def _nvsmi(query: str) -> list | None:
    """Run an nvidia-smi CSV query, returning a list of row strings."""
    try:
        out = subprocess.run(
            ['nvidia-smi', f'--query-{query}', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10)
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return [l.strip() for l in out.stdout.splitlines() if l.strip()]


def gpu_proc_mem_mb() -> float | None:
    """
    VRAM charged to THIS process, or None if the driver will not report it.

    NOTE: on a consumer Windows GPU running in WDDM mode (the normal case for
    a GeForce laptop), nvidia-smi reports used_gpu_memory as [N/A] for every
    process on the system -- the display driver owns the allocations, not the
    compute context. This therefore returns None on such machines and the
    whole-device delta below is the only usable signal. It is kept because it
    does work under TCC / on Linux, where it is the number you actually want.
    """
    rows = _nvsmi('compute-apps=pid,used_memory')
    if rows is None:
        return None
    pid = os.getpid()
    for line in rows:
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 2:
            continue
        try:
            if int(parts[0]) == pid:
                return float(parts[1])
        except ValueError:      # "[N/A]" under WDDM
            continue
    return None


def gpu_device_used_mb() -> float | None:
    """Total VRAM in use across the whole device, all processes."""
    rows = _nvsmi('gpu=memory.used')
    if not rows:
        return None
    try:
        return float(rows[0].split(',')[0])
    except ValueError:
        return None


# Device-wide VRAM at import time, before Taichi has allocated anything.
# Later readings are reported as a delta against this so the desktop's own
# consumption (~1 GB of browser / shell / compositor) is subtracted out.
_GPU_BASELINE_MB = gpu_device_used_mb()


_TI_DTYPE_BYTES = {
    'f16': 2, 'f32': 4, 'f64': 8,
    'i8': 1, 'i16': 2, 'i32': 4, 'i64': 8,
    'u8': 1, 'u16': 2, 'u32': 4, 'u64': 8,
}


def taichi_field_bytes(obj) -> int | None:
    """
    Sum the device footprint of every Taichi field held by `obj`.

    Walks the object's attributes rather than hardcoding a field list, so it
    stays correct as fields are added or renamed. This is the honest "size of
    the simulation state on the GPU" number: unlike a device-wide delta it is
    not polluted by Taichi's runtime pool, the JIT, or the desktop.

    Returns None if Taichi is not importable or the object holds no fields.
    """
    try:
        import taichi as ti
    except ImportError:
        return None

    total = 0
    found = False
    for value in vars(obj).values():
        try:
            if not isinstance(value, ti.Field):
                continue
            n_elem = 1
            for d in value.shape:
                n_elem *= int(d)
            # Vector / matrix fields carry n x m components per element.
            n_elem *= int(getattr(value, 'n', 1)) * int(getattr(value, 'm', 1))
            key = str(getattr(value, 'dtype', '')).split('.')[-1].strip()
            total += n_elem * _TI_DTYPE_BYTES.get(key, 4)
            found = True
        except Exception:                                     # noqa: BLE001
            continue
    return total if found else None


def mem_report(tag: str = '', sim=None) -> dict:
    """
    Print and return a memory snapshot.

    Keys: rss_mb (host), fields_mb (Taichi field footprint, needs `sim`),
    gpu_proc_mb (per-process VRAM, usually None on Windows), gpu_device_mb and
    gpu_delta_mb (device-wide usage, and its rise since process start).
    """
    rss_mb = None
    try:
        import psutil
        rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception as e:                                    # noqa: BLE001
        print(f"[Bench/mem] psutil unavailable: {e}", flush=True)

    fields_mb = None
    if sim is not None:
        b = taichi_field_bytes(sim)
        if b is not None:
            fields_mb = b / (1024 * 1024)

    gpu_proc_mb   = gpu_proc_mem_mb()
    gpu_device_mb = gpu_device_used_mb()
    gpu_delta_mb  = (gpu_device_mb - _GPU_BASELINE_MB
                     if gpu_device_mb is not None and _GPU_BASELINE_MB is not None
                     else None)

    def _f(v):
        return f"{v:8.1f} MB" if v is not None else "     n/a"

    label = f" {tag}" if tag else ""
    gpu_s = _f(gpu_proc_mb) if gpu_proc_mb is not None else f"{_f(gpu_delta_mb)} (device delta)"
    print(f"[Bench/mem]{label}  host RSS {_f(rss_mb)}   "
          f"ti fields {_f(fields_mb)}   GPU {gpu_s}", flush=True)

    snapshot = {'rss_mb': rss_mb, 'fields_mb': fields_mb,
                'gpu_proc_mb': gpu_proc_mb, 'gpu_device_mb': gpu_device_mb,
                'gpu_delta_mb': gpu_delta_mb}
    record_event('memory', tag=tag, **snapshot)
    return snapshot
