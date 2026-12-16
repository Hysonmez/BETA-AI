"""Streaming runtime: SensorProvider -> windows -> validator -> model -> event state machine -> JSONL."""

from __future__ import annotations

import queue
import resource
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Callable, Deque, Dict, Iterable, Optional

import numpy as np

from .contracts import VALID_ALL, SensorSample
from .events import EventConfig, JsonlLogger, WindowResult
from .inference import OnnxModel
from .preprocessing import StreamWindower, ValidationReport, ValidatorConfig, validate_window


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024.0 * 1024.0) if sys.platform == "darwin" else r / 1024.0


@dataclass
class RuntimeStats:
    samples: int = 0
    windows: int = 0
    invalid_windows: int = 0
    # bounded history so long live runs keep constant memory
    infer_ms: Deque[float] = field(default_factory=lambda: deque(maxlen=10000))
    e2e_ms: Deque[float] = field(default_factory=lambda: deque(maxlen=10000))  # newest sample -> decision
    started: float = field(default_factory=time.monotonic)
    # ADR-0031 (opt-in, run_stream(latency_stats=True)): window ready -> decision logged. None = not tracked, and
    # then summary() has exactly the keys it always had.
    win_ms: Optional[Deque[float]] = None
    hop_ms: Optional[float] = None
    win_max_ms: float = 0.0
    deadline_misses: int = 0
    # -inf, not 0.0: when every e2e value is negative (sample timestamps ahead of the host clock, O1 2026-12-16
    # yuk_cpu_varsayilan) a 0.0 start was reported as the "max" although no window measured it.
    e2e_max_ms: float = float("-inf")
    e2e_negative: int = 0  # e2e values < 0 seen (t_mono in the future): a timestamp fault, not a fast decision
    queue_depth_max: int = 0

    def track_latency(self, hop_ms: float) -> "RuntimeStats":
        self.win_ms = deque(maxlen=10000)
        self.hop_ms = float(hop_ms)
        return self

    def add_window_latency(self, ms: float) -> None:
        if self.win_ms is None:
            return
        self.win_ms.append(ms)
        self.win_max_ms = max(self.win_max_ms, ms)
        if self.hop_ms is not None and ms > self.hop_ms:
            self.deadline_misses += 1

    def summary(self) -> Dict[str, float]:
        out = {"samples": float(self.samples), "windows": float(self.windows),
               "invalid_windows": float(self.invalid_windows), "peak_rss_mb": peak_rss_mb(),
               "elapsed_s": time.monotonic() - self.started}
        for name, arr in (("infer", self.infer_ms), ("e2e", self.e2e_ms)):
            if arr:
                a = np.asarray(arr)
                out[f"{name}_mean_ms"] = float(a.mean())
                out[f"{name}_p95_ms"] = float(np.percentile(a, 95))
                out[f"{name}_p99_ms"] = float(np.percentile(a, 99))
        if self.win_ms is not None:  # new keys only; the existing ones above are unchanged
            out.update(self.latency_summary())
        return out

    def latency_summary(self) -> Dict[str, float]:
        """ADR-0031 keys: window processing latency p50/p99/max (last 10000 windows for the percentiles, all
        windows for max and deadline misses), hop period, e2e p50/max, deepest sensor queue seen."""
        out: Dict[str, float] = {"hop_ms": float(self.hop_ms or 0.0), "deadline_misses": float(self.deadline_misses),
                                 "win_max_ms": float(self.win_max_ms), "queue_depth_max": float(self.queue_depth_max)}
        if self.win_ms:
            a = np.asarray(self.win_ms)
            out["win_mean_ms"] = float(a.mean())
            out["win_p50_ms"] = float(np.percentile(a, 50))
            out["win_p99_ms"] = float(np.percentile(a, 99))
        if self.e2e_ms:
            out["e2e_p50_ms"] = float(np.percentile(np.asarray(self.e2e_ms), 50))
            out["e2e_max_ms"] = float(self.e2e_max_ms)
            if self.e2e_negative:  # key only when it happened, so a healthy run's summary is unchanged
                out["e2e_negative"] = float(self.e2e_negative)
        return out


class StopFlag:
    """SIGINT/SIGTERM -> graceful stop.

    The signal handler only sets a plain attribute and hands ``event.set()`` to a short-lived thread:
    ``threading.Event.set`` takes the event's non-reentrant condition lock, so calling it directly in the
    handler could deadlock when the main thread is interrupted while waiting on the same event (serve)."""

    def __init__(self):
        self.event = threading.Event()
        self.requested = False  # set by the signal handler (plain attribute: async-signal friendly)

    def _on_signal(self, *_):
        self.requested = True
        threading.Thread(target=self.event.set, name="stop-signal", daemon=True).start()

    def install(self) -> "StopFlag":
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, self._on_signal)
            except ValueError:  # not in main thread
                pass
        return self

    def __bool__(self) -> bool:
        return self.requested or self.event.is_set()


def sensor_stats_of(samples) -> Optional[Dict[str, int]]:
    """Counters of the REAL sensor behind ``samples`` (read errors, late reads, dropped slots, ...).

    Looks through ThreadedSource (``.provider``) and wrappers that expose ``sensor_stats`` (InjectingProvider),
    so the numbers describe the chip/bus, not a software wrapper. None if nothing exposes counters."""
    obj = samples
    for _ in range(4):
        nxt = getattr(obj, "provider", None)
        if nxt is None:
            break
        obj = nxt
    st = getattr(obj, "sensor_stats", None)
    if st is None:
        st = getattr(obj, "stats", None)
    if st is None:
        return None
    d = st.as_dict() if hasattr(st, "as_dict") else dict(getattr(st, "__dict__", {}))
    out = {k: int(v) for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    overflow = getattr(samples, "overflow", None)
    if overflow is not None:
        out["queue_overflow"] = int(overflow)
    return out


def check_window(win: StreamWindower, t: np.ndarray, x: np.ndarray, vcfg: ValidatorConfig) -> ValidationReport:
    """THE window-validity rule, shared by monitoring (run_stream) and learning (cli learn).

    Rule-based validator plus the driver's per-sample flags: a window containing a sample the driver marked
    unusable (valid == 0, e.g. an all-zero/all-one SPI frame) is invalid; a partially flagged one is noted."""
    rep = validate_window(t, x, vcfg)
    if win.last_valid_min == 0:  # driver flagged a sample as unusable (e.g. bus fault)
        rep.issues.append("sensor_flag_invalid")
        rep.ok = False
    elif win.last_valid_min < VALID_ALL:
        rep.issues.append("sensor_flag_partial")
    return rep


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as f:
            return f.read(256).replace(b"\x00", b"").decode("utf-8", "replace").strip() or None
    except OSError:
        return None


def _edgeai_version() -> Optional[str]:
    import shutil
    import subprocess

    if shutil.which("dpkg-query") is None:
        return None
    try:
        r = subprocess.run(["dpkg-query", "-W", "-f=${Version}", "t3-gem-o1-edgeai"], capture_output=True,
                           text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return (r.stdout.strip() or None) if r.returncode == 0 else None


def identity_record(model=None, source: Optional[str] = None, manifest=None) -> Dict[str, object]:
    """Who/what produced this log: board, OS, runtime, active backend, model and sensor source.

    Written as the FIRST record of every live/serve JSONL log (kind "identity"). Fields that cannot be
    determined on this machine are null, never guessed.

    Privacy: the host name itself is never written (logs and summaries may be committed as evidence).
    ``host_id`` is a short SHA-256 digest of it: enough to tell whether two logs come from the same machine,
    not enough to read the name back."""
    import hashlib
    import platform
    import socket

    try:
        import onnxruntime as ort

        ort_version: Optional[str] = getattr(ort, "__version__", None)
        available: Optional[list] = list(ort.get_available_providers())
    except Exception:  # noqa: BLE001 - identity must never stop a run
        ort_version, available = None, None
    info = getattr(model, "info", None)
    man = manifest if manifest is not None else getattr(model, "manifest", None)
    return {
        "t_wall": time.time(),
        "board_model": _read_text("/proc/device-tree/model"),
        "host_id": hashlib.sha256(socket.gethostname().encode("utf-8", "replace")).hexdigest()[:12],
        "kernel": platform.release(),
        "edgeai_version": _edgeai_version(),
        "onnxruntime_version": ort_version,
        "providers": available,
        "backend": getattr(info, "active", None),
        "session_providers": list(getattr(info, "session_providers", []) or []) or None,
        "model_version": getattr(man, "model_version", None),
        "onnx_sha256": getattr(man, "onnx_sha256", None),
        "source": source,
    }


class ThreadedSource:
    """Read a SensorProvider in a dedicated thread into a bounded queue.

    Keeps sampling on schedule while the main thread runs validation/inference/logging; if the
    consumer falls behind for longer than the queue covers, the NEWEST samples (those that do not fit
    into the full queue) are dropped and counted (overflow) instead of stalling the sensor loop.
    """

    _END = object()

    def __init__(self, provider, maxsize: int = 4096):
        self.provider = provider
        self.q: "queue.Queue[object]" = queue.Queue(maxsize=maxsize)
        self.overflow = 0
        self.error: Optional[BaseException] = None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name="sensor-reader", daemon=True)

    def _run(self) -> None:
        try:
            for s in self.provider:
                if self._stop.is_set():
                    break
                try:
                    self.q.put_nowait(s)
                except queue.Full:
                    self.overflow += 1
        except BaseException as exc:  # surfaced to the consumer
            self.error = exc
        finally:
            try:
                self.q.put(self._END, timeout=1.0)
            except queue.Full:
                pass

    def __iter__(self):
        self._t.start()
        try:
            while True:
                try:
                    item = self.q.get(timeout=0.5)
                except queue.Empty:
                    # stop() requested (shutdown, service liveness timer): do not wait for a reader thread
                    # that may be stuck inside a blocking read
                    if not self._t.is_alive() or self._stop.is_set():
                        break
                    continue
                if item is self._END:
                    break
                yield item
        finally:
            self.stop()
        if self.error is not None:
            raise self.error

    def stop(self) -> None:
        self._stop.set()
        stop = getattr(self.provider, "stop", None)
        if callable(stop):
            stop()
        if self._t.is_alive() and threading.current_thread() is not self._t:
            self._t.join(timeout=2.0)


def run_stream(samples: Iterable[SensorSample], model: OnnxModel, logger: JsonlLogger,
               stride: int = 32, event_cfg: Optional[EventConfig] = None,
               stop: Optional[StopFlag] = None, on_result: Optional[Callable[[WindowResult, object], None]] = None,
               max_windows: Optional[int] = None, measure_e2e: bool = True,
               monitor=None, snapshot_every_s: float = 1.0, spectrum_every_s: float = 0.25,
               device_baseline=None, latency_stats: bool = False, resource_every_s: float = 0.0,
               summary_extra: Optional[Dict[str, object]] = None) -> RuntimeStats:
    """Stream ``samples`` through windowing, validation, the model and the event logic into ``logger``.

    ADR-0031 (all off by default; with the defaults the log is the same as before): ``latency_stats`` adds the
    window processing latency keys to the summary (:meth:`RuntimeStats.latency_summary`), ``resource_every_s > 0``
    writes a ``resource`` record at that interval (:class:`tiny_aero.rt.ResourceSampler`), ``summary_extra`` is
    merged into the summary record (e.g. the applied real-time settings)."""
    from .monitor import Monitor  # local import: monitor imports runtime helpers indirectly

    m = model.manifest
    nominal = 1.0 / m.sample_rate_hz
    win = StreamWindower(window=m.window, stride=stride, max_dt=5 * nominal)
    vcfg = ValidatorConfig(sample_rate_hz=m.sample_rate_hz)
    # live / replay entry path: a null alarm rule falls back to $TINY_AERO_ALARM_MODE / $TINY_AERO_DEVICE_ALARM
    mon = monitor or Monitor(model, stride=stride, event_cfg=event_cfg, device_baseline=device_baseline,
                             alarm_from_env=True)
    stats = RuntimeStats()
    if latency_stats:
        stats.track_latency(1000.0 * stride / m.sample_rate_hz)
    sampler = None
    if resource_every_s and resource_every_s > 0:
        from .rt import ResourceSampler

        sampler = ResourceSampler(resource_every_s)
    sensor_q = getattr(samples, "q", None) if latency_stats else None  # ThreadedSource queue (backlog)
    t_snap = None
    t_spec = None
    from .spectrum import window_spectrum
    stim_state = None  # ADR-0013: log every stimulus on/off transition seen in the sample stream
    # ADR-0030 (opt-in): the consistency monitor gets the latest die temperature from the sample meta
    want_temp = getattr(mon, "consistency", None) is not None
    temp_c = None
    error: Optional[str] = None
    try:
        for s in samples:
            if stop is not None and stop:
                break
            stats.samples += 1
            if want_temp and s.meta:
                v = s.meta.get("temp_c")
                if v is not None:  # keep the last good reading (chain.py can emit temp_c=None)
                    temp_c = v
            mode = s.meta.get("stimulus_mode") if s.meta else None
            injecting = "+inject" in s.source  # ADR-0029: extra (additive) labels only in injection runs
            if mode is not None and mode != stim_state:  # log commands, not every square-wave toggle
                stim_state = mode
                kind = "inject" if injecting else "selftest"
                rec = {"t_mono": s.t_mono, "mode": mode, "active": mode != "off", "stimulus_kind": kind,
                       "source": s.source}
                if injecting:
                    rec.update(simule=True, fault=(s.meta or {}).get("fault"))
                    if (s.meta or {}).get("fault_t_on") is not None:
                        rec["fault_t_on"] = s.meta["fault_t_on"]
                logger.write("stimulus", rec)
            resets = win.resets
            out = win.push(s)
            if injecting and win.resets != resets:
                logger.write("window_reset", {"t_mono": s.t_mono, "resets": win.resets, "source": s.source})
            if out is None:
                continue
            t_ready = time.monotonic() if latency_stats else 0.0
            t, x = out
            rep = check_window(win, t, x, vcfg)
            r, records = (mon.process(float(t[-1]), x, rep, s.source, temp_c=temp_c) if want_temp
                          else mon.process(float(t[-1]), x, rep, s.source))
            e2e_ms = (time.monotonic() - s.t_mono) * 1000.0
            stats.windows += 1
            stats.invalid_windows += 0 if rep.ok else 1
            stats.infer_ms.append(r.latency_ms)
            if measure_e2e:  # only meaningful when t_mono is the live monotonic clock
                stats.e2e_ms.append(e2e_ms)
            if injecting:  # which windows contain simulated (injected) samples
                n_inj = win.count_meta("injected")
                logger.write("window", {**asdict(r), "simule": n_inj > 0, "inject_samples": n_inj})
            else:
                logger.write("window", r)
            for kind, payload in records:
                logger.write(kind, payload)
            if latency_stats:  # decision is in the log now
                stats.add_window_latency((time.monotonic() - t_ready) * 1000.0)
                if measure_e2e:
                    stats.e2e_max_ms = max(stats.e2e_max_ms, e2e_ms)
                    stats.e2e_negative += 1 if e2e_ms < 0 else 0
                if sensor_q is not None:
                    try:
                        stats.queue_depth_max = max(stats.queue_depth_max, sensor_q.qsize())
                    except (AttributeError, NotImplementedError):
                        sensor_q = None
            if sampler is not None and sampler.due():
                logger.write("resource", sampler.sample())
            if spectrum_every_s > 0 and (t_spec is None or r.t_mono - t_spec >= spectrum_every_s):
                t_spec = r.t_mono
                logger.write("spectrum", {"t_mono": r.t_mono, **window_spectrum(x, m.sample_rate_hz)})
            if t_snap is None or r.t_mono - t_snap >= snapshot_every_s:
                t_snap = r.t_mono
                logger.write("health", {"t_mono": r.t_mono, **mon.snapshot(), "sensor_stats": sensor_stats_of(samples)})
            if on_result is not None:
                on_result(r, mon.fsm.state)
            if max_windows is not None and stats.windows >= max_windows:
                break
    except BaseException as exc:
        if not getattr(exc, "clean_stop", False):  # e.g. the service's shutdown signal is not an error
            error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        # always written, also when the sensor/model failed: a crashed run still leaves its numbers
        try:
            snap = {k: v for k, v in mon.snapshot().items() if k in ("health_index", "sensor_health",
                                                                     "novel_episodes")}
        except Exception:  # noqa: BLE001 - the summary must not mask the original error
            snap = {}
        logger.write("summary", {**stats.summary(), "dropped_out_of_order": win.dropped,
                                 "queue_overflow": getattr(samples, "overflow", 0),
                                 "window_resets": win.resets, "backend": model.info.active,
                                 "model_version": m.model_version, "explanations": mon.n_explanations,
                                 **snap, "sensor_stats": sensor_stats_of(samples), "error": error,
                                 **(summary_extra or {})})
    return stats
