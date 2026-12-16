"""Software sensor chain that copies the training-data filter (ADR-0023).

The UAV-FD training data passed ArduPilot's ``LowPassFilter2p`` (2nd-order Butterworth, bilinear transform with
pre-warping) at 20 Hz on the accelerometer and 46 Hz on the gyroscope. The default live chain (``dlpf``) uses
the ICM-20948 on-chip DLPF at the nearest bandwidths instead (23.9 / 51.2 Hz; filter type not documented).
The chains here keep the on-chip DLPF wide and apply the training filter in software:

``ardupilot-1125``  chip DLPFCFG 7 (473 / 361.4 Hz) at divider 0 = 1125 Hz, software biquad at 1125 Hz, then
                    keep every 3rd filtered sample -> 375 Hz
``ardupilot-375``   chip DLPFCFG 2 (111.4 / 119.5 Hz) at divider 2 = 375 Hz, software biquad at 375 Hz

Both need the hardware FIFO read mode. STATUS: simulator and emulation only; NOT yet run on the O1 board. The
default chain stays ``dlpf`` until the pre-registered board check of ADR-0023 passes.

:class:`SensorChainProvider` wraps the live provider and processes one FIFO burst at a time. Per sample it keeps
the validity bits, the self-test labels and the timestamps:

- the filter state starts at steady state on the first sample (as ``LowPassFilter2p`` does), and restarts after a
  FIFO reset / lost frames, a timestamp gap (> ``gap_periods`` input periods) or a sample with ``valid == 0``
  (such a sample is passed through raw and never enters the filter state);
- a forward jump of the timestamps that the driver marks ``timestamp_reanchor`` WITHOUT a FIFO reset or lost
  frames is a correction of the timeline, not a gap in the data (the FIFO frames are contiguous): the filter
  keeps running (counted in ``reanchor_continued``);
- decimation keeps the NEWEST sample of each group (lowest latency); its timestamp and meta are used, the
  validity is the AND over the group and markers of the older samples (FIFO reset, saturation, ...) are carried;
- a group cut short by a gap is dropped (counted in ``stats.dropped`` of the wrapper), so the output timeline
  shows the gap instead of an irregular sample.

Pure Python (no numpy) to keep the per-sample cost low on the board's ARM cores.

ADR-0027 ("v2", opt-in with ``impl="v2"`` / ``$TINY_AERO_CHAIN_IMPL=v2``): the wrapper takes whole FIFO drains as
raw bytes from the driver (:meth:`Icm20948Provider.read_raw_burst`, fast 2-ioctl drain), decodes them with one
``struct.unpack`` and runs scaling + biquad + decimation in one loop (:meth:`ChainFilter.push_burst`).
``SensorSample`` and meta are built only for the kept outputs; flagged frames (FIFO reset / lost frames, timestamp
re-anchor, saturation, dead bus, timestamp gap) go through :meth:`ChainFilter.push` with the same state. The output
is the same as v1 (tests compare them sample by sample). STATUS: simulator only; NOT yet run on the O1 board.
"""

from __future__ import annotations

import math
import struct
from collections import deque
from dataclasses import dataclass, replace
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

from ..contracts import VALID_ALL, SensorSample
from .base import SensorProvider
from .icm20948_spi import FIFO_FRAME_LEN, Icm20948Config, Icm20948Provider, odr_hz

TRAIN_ACCEL_HZ = 20.0  # ArduPilot INS_ACCEL_FILTER in UAV-FD
TRAIN_GYRO_HZ = 46.0  # ArduPilot INS_GYRO_FILTER in UAV-FD
DEFAULT_CHAIN = "dlpf"
CHAINS = ("dlpf", "ardupilot-375", "ardupilot-1125")
GAP_PERIODS = 1.5
MAX_BURST = 256  # samples taken from the inner provider per processing block
# meta keys of older samples in a decimation group that must survive into the output sample
_CARRY = ("fifo_reset", "timestamp_reanchor", "saturated", "bus_suspect", "stale", "rate_fault", "rate_suspect",
          "timestamp_backstep", "backstep_overlap")
CHAIN_IMPLS = ("v1", "v2")  # ADR-0023 per-sample path / ADR-0027 fused raw-burst path
DEFAULT_CHAIN_IMPL = "v1"
CHAIN_IMPL_ENV = "TINY_AERO_CHAIN_IMPL"
_DEAD_ZERO = b"\x00" * FIFO_FRAME_LEN
_DEAD_ONES = b"\xff" * FIFO_FRAME_LEN
_UNPACK: Dict[int, Callable] = {}


def _unpacker(n: int) -> Callable:
    """``struct.Struct(">{6n}h").unpack`` for a burst of n frames (cached)."""
    u = _UNPACK.get(n)
    if u is None:
        u = _UNPACK[n] = struct.Struct(f">{6 * n}h").unpack
    return u


def _as_int(v: object) -> int:
    return int(v) if isinstance(v, (int, float)) else 0


def butter2_lowpass(fc: float, fs: float) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """2nd-order Butterworth low-pass, bilinear transform with pre-warping -> ((b0, b1, b2), (1, a1, a2)).

    Same design as ArduPilot ``LowPassFilter2p`` (ohm = tan(pi fc / fs), Q = 1/sqrt(2)); equal to
    ``scipy.signal.butter(2, fc / (fs / 2))``."""
    if not 0 < fc < fs / 2:
        raise ValueError(f"cutoff {fc} Hz must be in (0, fs/2 = {fs / 2} Hz)")
    k = math.tan(math.pi * fc / fs)
    q = 1.0 / math.sqrt(2.0)
    norm = 1.0 / (1.0 + k / q + k * k)
    b0 = k * k * norm
    return (b0, 2.0 * b0, b0), (1.0, 2.0 * (k * k - 1.0) * norm, (1.0 - k / q + k * k) * norm)


@dataclass(frozen=True)
class ChainSpec:
    """One software chain: chip configuration + software filter + decimation."""

    name: str
    accel_dlpf: int
    gyro_dlpf: int
    sample_rate_div: int
    decimation: int
    accel_hz: float = TRAIN_ACCEL_HZ
    gyro_hz: float = TRAIN_GYRO_HZ

    @property
    def chip_rate_hz(self) -> float:
        return odr_hz(self.sample_rate_div)

    @property
    def output_rate_hz(self) -> float:
        return self.chip_rate_hz / self.decimation

    def chip_config(self, **kw) -> Icm20948Config:
        """Driver configuration for this chain (always the hardware FIFO read mode)."""
        kw.setdefault("read_mode", "fifo")
        return Icm20948Config(accel_dlpf=self.accel_dlpf, gyro_dlpf=self.gyro_dlpf,
                              sample_rate_div=self.sample_rate_div, **kw)


CHAIN_SPECS: Dict[str, ChainSpec] = {
    "ardupilot-1125": ChainSpec("ardupilot-1125", accel_dlpf=7, gyro_dlpf=7, sample_rate_div=0, decimation=3),
    "ardupilot-375": ChainSpec("ardupilot-375", accel_dlpf=2, gyro_dlpf=2, sample_rate_div=2, decimation=1),
}


class ChainFilter:
    """Streaming 6-channel biquad (transposed direct form II) + decimator, sample by sample.

    ``push`` returns an output tuple ``(t, [6 values], valid, meta)`` when a decimation group completes, else None.
    Feeding the samples of a stream in any block split gives the same output (no block state besides the filter)."""

    def __init__(self, spec: ChainSpec, fs_in: float, gap_periods: float = GAP_PERIODS) -> None:
        if not fs_in > 0:
            raise ValueError("fs_in must be > 0")
        if spec.decimation < 1:
            raise ValueError("decimation must be >= 1")
        self.spec = spec
        self.fs_in = float(fs_in)
        self.decimation = int(spec.decimation)
        self.max_dt = gap_periods / self.fs_in
        ba = butter2_lowpass(spec.accel_hz, fs_in)
        bg = butter2_lowpass(spec.gyro_hz, fs_in)
        self.coeffs = [ba] * 3 + [bg] * 3
        self._b0 = [c[0][0] for c in self.coeffs]
        self._b1 = [c[0][1] for c in self.coeffs]
        self._b2 = [c[0][2] for c in self.coeffs]
        self._a1 = [c[1][1] for c in self.coeffs]
        self._a2 = [c[1][2] for c in self.coeffs]
        self.resets = 0  # filter restarts after the first one (gap, FIFO reset, invalid sample)
        self.resets_by_reason: Dict[str, int] = {"gap": 0, "fifo_reset": 0, "invalid_sample": 0}
        self.reanchor_continued = 0  # timestamp re-anchors (no lost frames) the filter ran through
        self.partial_dropped = 0  # samples of decimation groups cut short by a gap
        self.reset()

    def reset(self) -> None:
        self._z1: Optional[List[float]] = None  # None -> initialise from the next valid sample
        self._z2: List[float] = [0.0] * 6
        self._last_t: Optional[float] = None
        self._n = 0  # samples in the current decimation group
        self._g_valid = 0
        self._g_meta: Dict[str, object] = {}
        self._g_lost = 0

    def _init_state(self, x: Sequence[float]) -> None:
        """Steady state for a constant input x (DC gain 1): y = x, z1 = x (1 - b0), z2 = x (b2 - a2)."""
        self._z1 = [x[i] * (1.0 - self._b0[i]) for i in range(6)]
        self._z2 = [x[i] * (self._b2[i] - self._a2[i]) for i in range(6)]

    def push(self, t: float, x: Sequence[float], valid: int,
             meta: Optional[Dict[str, object]]) -> Optional[Tuple[float, List[float], int, Dict[str, object]]]:
        reason = None
        lost = bool(meta and ("fifo_reset" in meta or meta.get("fifo_lost")))
        if self._last_t is not None and t - self._last_t > self.max_dt:
            if meta and meta.get("timestamp_reanchor") and not lost:
                self.reanchor_continued += 1  # timeline correction, contiguous frames: not a gap in the data
            else:
                reason = "gap"
        if lost:
            reason = "fifo_reset"
        if reason is not None:
            self.partial_dropped += self._n
            self._n = 0
            self._g_meta, self._g_lost = {}, 0
            if self._z1 is not None:
                self.resets += 1
                self.resets_by_reason[reason] += 1
                self._z1 = None
        self._last_t = t
        if not valid:
            if self._z1 is not None:
                self.resets += 1
                self.resets_by_reason["invalid_sample"] += 1
                reason = reason or "invalid_sample"
            self._z1 = None  # never filter a dead-bus frame; restart at the next valid sample
            y = list(x)
        else:
            if self._z1 is None:
                self._init_state(x)
            z1, z2 = self._z1, self._z2
            assert z1 is not None
            b0, b1, b2, a1, a2 = self._b0, self._b1, self._b2, self._a1, self._a2
            y = [0.0] * 6
            for i in range(6):
                xi = x[i]
                yi = b0[i] * xi + z1[i]
                z1[i] = b1[i] * xi - a1[i] * yi + z2[i]
                z2[i] = b2[i] * xi - a2[i] * yi
                y[i] = yi
        # decimation group bookkeeping
        if self._n == 0:
            self._g_valid = valid
        else:
            self._g_valid &= valid
        if meta and self._n + 1 < self.decimation:  # an older sample of the group: keep its markers
            for k in _CARRY:
                if k in meta:
                    self._g_meta[k] = meta[k]
            self._g_lost += _as_int(meta.get("fifo_lost"))
        if reason is not None:
            self._g_meta["chain_reset"] = reason
        self._n += 1
        if self._n < self.decimation:
            return None
        out_meta = dict(meta) if meta else {}
        if self._g_meta:
            for k, v in self._g_meta.items():
                out_meta.setdefault(k, v)
        if self._g_lost:
            out_meta["fifo_lost"] = _as_int(out_meta.get("fifo_lost")) + self._g_lost
        valid_out = self._g_valid
        self._n = 0
        self._g_meta, self._g_lost = {}, 0
        return t, y, valid_out, out_meta

    def push_burst(self, vals: Sequence[int], n: int, sa: float, sg: float, t_anchor: float, i_first: int,
                   i_anchor: int, period: float, flagged: Optional[Dict[int, Tuple[int, Dict[str, object]]]],
                   clean_meta: Callable[[int], Dict[str, object]]) -> List[Tuple[float, List[float], int, Dict[str, object]]]:
        """ADR-0027 fused path: ``n`` frames of raw counts ``vals`` (6 per frame), scaled by ``sa`` (accel) /
        ``sg`` (gyro); frame k has the timestamp ``t_anchor + (i_first + k - i_anchor) * period``.

        Equivalent to calling :meth:`push` once per frame (same arithmetic in the same order, so the result is
        bit-identical): ``flagged[k] = (valid, meta)`` frames and frames after a timestamp gap go through
        :meth:`push` itself; every other frame is a clean one (valid == VALID_ALL, no marker in its meta), whose
        meta ``clean_meta(k)`` is built only when it becomes an output. Returns the outputs like :meth:`push`."""
        out: List[Tuple[float, List[float], int, Dict[str, object]]] = []
        b0a, b1a, b2a, a1a, a2a = self._b0[0], self._b1[0], self._b2[0], self._a1[0], self._a2[0]
        b0g, b1g, b2g, a1g, a2g = self._b0[3], self._b1[3], self._b2[3], self._a1[3], self._a2[3]
        dec, max_dt, push = self.decimation, self.max_dt, self.push
        last_t = self._last_t
        k = 0
        while k < n:
            t = t_anchor + (i_first + k - i_anchor) * period
            j = 6 * k
            x0, x1, x2 = vals[j] * sa, vals[j + 1] * sa, vals[j + 2] * sa
            x3, x4, x5 = vals[j + 3] * sg, vals[j + 4] * sg, vals[j + 5] * sg
            fl = flagged.get(k) if flagged else None
            if fl is not None or (last_t is not None and t - last_t > max_dt):
                if fl is None:
                    fl = (VALID_ALL, clean_meta(k))
                self._last_t = last_t
                r = push(t, (x0, x1, x2, x3, x4, x5), fl[0], fl[1])
                if r is not None:
                    out.append(r)
                last_t = self._last_t
                k += 1
                continue
            last_t = t
            z1 = self._z1
            if z1 is None:
                self._init_state((x0, x1, x2, x3, x4, x5))
                z1 = self._z1
                assert z1 is not None
            z2 = self._z2
            y0 = b0a * x0 + z1[0]
            z1[0] = b1a * x0 - a1a * y0 + z2[0]
            z2[0] = b2a * x0 - a2a * y0
            y1 = b0a * x1 + z1[1]
            z1[1] = b1a * x1 - a1a * y1 + z2[1]
            z2[1] = b2a * x1 - a2a * y1
            y2 = b0a * x2 + z1[2]
            z1[2] = b1a * x2 - a1a * y2 + z2[2]
            z2[2] = b2a * x2 - a2a * y2
            y3 = b0g * x3 + z1[3]
            z1[3] = b1g * x3 - a1g * y3 + z2[3]
            z2[3] = b2g * x3 - a2g * y3
            y4 = b0g * x4 + z1[4]
            z1[4] = b1g * x4 - a1g * y4 + z2[4]
            z2[4] = b2g * x4 - a2g * y4
            y5 = b0g * x5 + z1[5]
            z1[5] = b1g * x5 - a1g * y5 + z2[5]
            z2[5] = b2g * x5 - a2g * y5
            if self._n == 0:
                self._g_valid = VALID_ALL
            else:
                self._g_valid &= VALID_ALL
            self._n += 1
            k += 1
            if self._n < dec:
                continue
            out_meta = clean_meta(k - 1)
            if self._g_meta:
                for key, v in self._g_meta.items():
                    out_meta.setdefault(key, v)
            if self._g_lost:
                out_meta["fifo_lost"] = _as_int(out_meta.get("fifo_lost")) + self._g_lost
            out.append((t, [y0, y1, y2, y3, y4, y5], self._g_valid, out_meta))
            self._n = 0
            self._g_meta, self._g_lost = {}, 0
        self._last_t = last_t
        return out


class ChainSensorStats:
    """Read-only view: the real sensor's counters (attributes delegate to them) and, in :meth:`as_dict`, the
    counters that only exist in the FIFO driver and the chain, so they reach the live summary
    (``sensor_stats``) and the board verdict:

    startup_flushes          FIFO full before the first sample was delivered: flushed once, NOT a FIFO reset
    chain_resets_gap / _fifo_reset / _invalid_sample   filter restarts by reason
    chain_reanchor_continued timestamp re-anchors without lost frames that the filter ran through
    chain_partial_dropped    samples of decimation groups cut short by a restart"""

    def __init__(self, prov: "SensorChainProvider") -> None:
        self._prov = prov

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._prov.inner.stats, name)

    def as_dict(self) -> Dict[str, int]:
        inner, f = self._prov.inner, self._prov.filter
        d = dict(inner.stats.as_dict())
        d["startup_flushes"] = int(getattr(inner, "startup_flushes", 0))
        for reason, n in f.resets_by_reason.items():
            d[f"chain_resets_{reason}"] = int(n)
        d["chain_reanchor_continued"] = int(f.reanchor_continued)
        d["chain_partial_dropped"] = int(f.partial_dropped)
        if self._prov.impl == "v2":  # ADR-0027: make the implementation and its settings visible in the log
            d["chain_impl_v2"] = 1
            cfg = getattr(inner, "config", None)
            d["spi_hz"] = int(getattr(inner, "speed_hz", 0) or 0)
            d["fifo_drain_samples"] = int(getattr(cfg, "fifo_drain_samples", 0) or 0)
            d["fifo_fast"] = int(bool(getattr(cfg, "fifo_fast", False)))
        return d


class SensorChainProvider(SensorProvider):
    """Wraps a live provider (normally an ICM-20948 in FIFO mode) with :class:`ChainFilter` (ADR-0023).

    Source id ``<inner>+chain-<name>``; ``nominal_rate_hz`` is the chain's output rate. ``sensor_stats`` exposes
    the real sensor's counters (FIFO resets, drops, read errors) like the other wrappers, plus the start-up flush
    and the chain's restart counters (:class:`ChainSensorStats`)."""

    def __init__(self, inner: SensorProvider, spec: ChainSpec, gap_periods: float = GAP_PERIODS,
                 impl: str = DEFAULT_CHAIN_IMPL) -> None:
        if impl not in CHAIN_IMPLS:
            raise ValueError(f"impl must be one of {CHAIN_IMPLS}")
        if impl == "v2" and not (isinstance(inner, Icm20948Provider) and inner.config.read_mode == "fifo"):
            raise ValueError("chain impl v2 needs an Icm20948Provider in FIFO read mode")
        self.impl = impl
        self.inner = inner
        self.spec = spec
        self.filter = ChainFilter(spec, inner.nominal_rate_hz, gap_periods=gap_periods)
        super().__init__(f"{inner.source_id}+chain-{spec.name}", inner.nominal_rate_hz / spec.decimation,
                         is_live=inner.is_live, clock=getattr(inner, "_clock", None))
        self._out: Deque[SensorSample] = deque()
        self.bursts = 0

    @property
    def sensor_stats(self) -> "ChainSensorStats":
        """The real sensor's counters plus the chain's own (``stats`` counts the wrapper's output)."""
        return ChainSensorStats(self)

    def _open(self) -> None:
        if self.impl == "v2":
            self.inner.raw_bursts = True  # type: ignore[attr-defined]
        self.inner.open()
        self.filter.reset()
        self._out.clear()

    def _close(self) -> None:
        self.inner.close()

    def stop(self) -> None:
        super().stop()
        self.inner.stop()

    def _read_burst(self) -> List[SensorSample]:
        """One sample, plus every sample the inner provider already holds from the same FIFO drain."""
        s = self.inner.read()
        if s is None:
            return []
        burst = [s]
        buffered = getattr(self.inner, "buffered_samples", None)
        while callable(buffered) and buffered() > 0 and len(burst) < MAX_BURST:
            nxt = self.inner.read()
            if nxt is None:
                break
            burst.append(nxt)
        return burst

    def _process_raw(self, b) -> None:
        """ADR-0027: one raw FIFO burst through the fused filter; SensorSample only for the outputs. The meta and
        validity of a frame are the ones the driver's per-frame path would give it (see Icm20948Provider)."""
        inner = self.inner
        n, data = b.n, b.data
        vals = _unpacker(n)(data)
        temp_c, labels, meta0 = b.temp_c, b.labels, b.meta0
        meta_all = getattr(b, "meta_all", None) or {}  # markers for every frame (rate fault / backstep overlap)
        flagged: Dict[int, Tuple[int, Dict[str, object]]] = {}
        suspicious = 32767 in vals or -32768 in vals or _DEAD_ZERO in data or _DEAD_ONES in data
        if meta0 or suspicious or meta_all:
            validity = Icm20948Provider._validity
            for k in (range(n) if suspicious or meta_all else (0,)):
                frame = data[k * FIFO_FRAME_LEN:(k + 1) * FIFO_FRAME_LEN]
                raw = vals[6 * k:6 * k + 6]
                dead = frame == _DEAD_ONES or frame == _DEAD_ZERO
                if (not meta_all and not (k == 0 and meta0) and not dead and 32767 not in raw
                        and -32768 not in raw):
                    continue
                meta: Dict[str, object] = {"temp_c": temp_c}
                if meta_all:
                    meta.update(meta_all)
                if k == 0:
                    meta.update(meta0)
                if labels is not None:
                    on, label = labels[k]
                    meta["stimulus"] = 1 if on else 0
                    meta["stimulus_mode"] = label
                flagged[k] = (validity(raw, dead, meta), meta)

        if labels is None:
            def clean_meta(k: int) -> Dict[str, object]:
                return {"temp_c": temp_c}
        else:
            def clean_meta(k: int) -> Dict[str, object]:
                on, label = labels[k]
                return {"temp_c": temp_c, "stimulus": 1 if on else 0, "stimulus_mode": label}

        cfg = inner.config  # type: ignore[attr-defined]
        outs = self.filter.push_burst(vals, n, cfg.accel_scale, cfg.gyro_scale, b.t_anchor, b.i_first, b.i_anchor,
                                      b.period, flagged, clean_meta)
        src, append, take = self.source_id, self._out.append, self._take_seq
        for t, y, valid, meta in outs:
            append(SensorSample(t_mono=t, source=src, seq=take(), ax=y[0], ay=y[1], az=y[2], gx=y[3], gy=y[4],
                                gz=y[5], valid=valid, meta=meta))

    def _next_sample_v2(self) -> Optional[SensorSample]:
        while not self._out:
            if self.stop_event.is_set():
                return None
            b = self.inner.read_raw_burst()  # type: ignore[attr-defined]
            if b is None:
                return None
            self.bursts += 1
            dropped_before = self.filter.partial_dropped
            self._process_raw(b)
            self.stats.dropped += self.filter.partial_dropped - dropped_before
        return self._out.popleft()

    def _next_sample(self) -> Optional[SensorSample]:
        if self.impl == "v2":
            return self._next_sample_v2()
        while not self._out:
            if self.stop_event.is_set():
                return None
            burst = self._read_burst()
            if not burst:
                return None
            self.bursts += 1
            dropped_before = self.filter.partial_dropped
            push = self.filter.push
            for s in burst:
                r = push(s.t_mono, (s.ax, s.ay, s.az, s.gx, s.gy, s.gz), s.valid, s.meta)
                if r is not None:
                    t, y, valid, meta = r
                    self._out.append(replace(s, t_mono=t, source=self.source_id, seq=self._take_seq(), ax=y[0], ay=y[1], az=y[2],
                                             gx=y[3], gy=y[4], gz=y[5], valid=valid, meta=meta))
            self.stats.dropped += self.filter.partial_dropped - dropped_before
        return self._out.popleft()
