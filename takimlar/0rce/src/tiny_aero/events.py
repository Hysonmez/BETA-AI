"""Event state machine with hysteresis/debounce on top of per-window model outputs.

States: INITIALIZING, NORMAL, SUSPECTED_ANOMALY, ANOMALY, SENSOR_INVALID, UNKNOWN, DEGRADED.

* SENSOR_INVALID comes from the rule-based validator and overrides the model (the model output is
  not trusted on invalid data).
* A window whose max probability is below ``unknown_threshold`` yields UNKNOWN instead of a forced
  class.
* An anomaly must be seen in ``enter_count`` consecutive windows to move SUSPECTED -> ANOMALY, and
  ``exit_count`` consecutive normal windows are required to return to NORMAL (hysteresis), so one
  bad window cannot latch a permanent alarm and one good window cannot clear a real one.
* DEGRADED: inference is slower than the window update period (real-time budget exceeded). It is a
  flag on top of the class logic: it never masks or clears SUSPECTED_ANOMALY / ANOMALY.
* UNKNOWN windows while an anomaly is suspected or latched are a "hold": no state change and no
  counter reset, so low-confidence windows cannot clear an alarm.
* ADR-0024 (opt-in): ``alarm_mode`` "ewma" / "cusum" replaces the consecutive-window count by an
  evidence-accumulating statistic on z = logit(1 - P(normal)) (clipped to [-6, 6]); see ``alarm_z``.
  Idle windows count as z = -6, unknown windows update the statistic, invalid windows freeze it and
  entering SENSOR_INVALID resets it. ANOMALY <=> statistic active.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import IO, Any, Deque, Dict, List, Optional

from .contracts import json_safe

ALARM_MODES = ("consecutive", "ewma", "cusum")
ALARM_MODE_ENV = "TINY_AERO_ALARM_MODE"
Z_CLIP = 6.0  # |z| bound of the evidence statistic (ADR-0020 (c), ADR-0024)
P_EPS = 1e-9
# ADR-0024 md. 5: parameters used when "ewma" / "cusum" is chosen without explicit values. No candidate met the
# pre-registered OOF rule, so these are the matched-comparison picks (most onsets detected, then fewest false alarms)
# of benchmarks/dogrulama_2026-12-16/alarm_kanit_oof.json -> optin_parameters. "Detected" is the ADR-0015 count, which
# includes onsets where an alarm was already active (14 of 30 for EWMA (0.2, -1)); convenience values for the opt-in
# modes, not a validation claim. The default mode stays "consecutive".
DEFAULT_EWMA = (0.2, -1.0)  # (lambda, c)
DEFAULT_CUSUM = (0.0, 16.0)  # (kappa, h)


def alarm_z(p_normal: float) -> float:
    """z = logit(1 - P(normal)), P clipped to [1e-9, 1 - 1e-9], z clipped to [-6, 6].

    The single definition used by the runtime and by training.alarm_oof (parity by construction)."""
    pn = min(max(float(p_normal), P_EPS), 1.0 - P_EPS)
    return min(max(math.log((1.0 - pn) / pn), -Z_CLIP), Z_CLIP)


def parse_alarm_mode(spec: Optional[str]) -> Dict[str, Any]:
    """"consecutive" | "ewma" | "cusum" | "ewma:LAMBDA,C" | "cusum:KAPPA,H" -> EventConfig keyword arguments.

    Raises ValueError on anything else (a typo must not silently fall back to the default rule)."""
    if spec is None or not str(spec).strip():
        return {}
    text = str(spec).strip().lower()
    mode, _, params = text.partition(":")
    mode = mode.strip()
    if mode not in ALARM_MODES:
        raise ValueError(f"alarm mode must be one of {ALARM_MODES} (optionally 'ewma:LAMBDA,C' / 'cusum:KAPPA,H'), "
                         f"got {spec!r}")
    out: Dict[str, Any] = {"alarm_mode": mode}
    if not params:
        return out
    if mode == "consecutive":
        raise ValueError("alarm mode 'consecutive' takes no parameters")
    try:
        a, b = (float(v) for v in params.split(","))
    except ValueError:
        raise ValueError(f"alarm mode parameters must be two numbers, got {params!r}") from None
    if mode == "ewma":
        out.update(ewma_lambda=a, ewma_c=b)
    else:
        out.update(cusum_k=a, cusum_h=b)
    _check_params(mode, out.get("ewma_lambda", DEFAULT_EWMA[0]), out.get("ewma_c", DEFAULT_EWMA[1]),
                  out.get("cusum_k", DEFAULT_CUSUM[0]), out.get("cusum_h", DEFAULT_CUSUM[1]))
    return out


def alarm_mode_from_env() -> Dict[str, Any]:
    """EventConfig keyword arguments from $TINY_AERO_ALARM_MODE (empty dict if unset)."""
    return parse_alarm_mode(os.environ.get(ALARM_MODE_ENV))


def _check_params(mode: str, lam: float, c: float, k: float, h: float) -> None:
    finite = all(math.isfinite(v) for v in (lam, c, k, h))
    if not finite:
        raise ValueError("alarm parameters must be finite")
    if mode == "ewma" and not 0.0 < lam <= 1.0:
        raise ValueError("ewma lambda must be in (0, 1]")
    if mode == "cusum" and not h > 0.0:
        raise ValueError("cusum h must be > 0")


class State(str, Enum):
    INITIALIZING = "INITIALIZING"
    NORMAL = "NORMAL"
    SUSPECTED_ANOMALY = "SUSPECTED_ANOMALY"
    ANOMALY = "ANOMALY"
    SENSOR_INVALID = "SENSOR_INVALID"
    UNKNOWN = "UNKNOWN"
    DEGRADED = "DEGRADED"


@dataclass
class WindowResult:
    t_mono: float
    source: str
    predicted: str  # class name, or "unknown"
    confidence: float
    probs: Dict[str, float]
    valid: bool
    issues: List[str]
    latency_ms: float
    backend: str
    model_version: str
    severity: Optional[Dict[str, object]] = None  # damage-severity estimate (only meaningful for abnormal_vibration)


@dataclass
class Event:
    t_mono: float
    t_wall: float
    state: str
    previous: str
    label: Optional[str]
    confidence: float
    reason: str


@dataclass
class EventConfig:
    # ADR-0016: chosen on TRAIN+VAL flights only (pre-registered grid and rule): 6 consecutive anomaly windows
    # (~0.51 s at stride 32 / 375 Hz) to raise ANOMALY; it was 2 before (8 false alarm episodes in 117 s of
    # healthy test flight, ADR-0015). Exit after 3 normal windows.
    enter_count: int = 6
    exit_count: int = 3
    # ADR-0017: optional k-of-n voting instead of consecutive windows (vote_window = 0 -> consecutive rule).
    # Anomaly-class windows vote 1, normal/idle vote 0, "unknown" does not vote; ANOMALY when >= vote_k of the
    # last vote_window votes are 1. Exit is unchanged (exit_count consecutive normal windows).
    vote_window: int = 0
    vote_k: int = 0
    invalid_count: int = 2
    latency_budget_ms: float = 85.3  # = stride / sample_rate (32 / 375 Hz); runtime sets it explicitly
    normal_class: str = "normal"
    # ADR-0024: "consecutive" (default, enter_count / vote rule above) or an evidence-accumulating statistic on
    # z = alarm_z(P(normal)): "ewma" (E >= c enters, E < c - 2 exits) or "cusum" (S >= h enters, S <= 0 exits,
    # S capped at 2h). Same definitions as training.alarm_oof.flags_ewma / flags_cusum.
    alarm_mode: str = "consecutive"
    ewma_lambda: float = DEFAULT_EWMA[0]
    ewma_c: float = DEFAULT_EWMA[1]
    cusum_k: float = DEFAULT_CUSUM[0]
    cusum_h: float = DEFAULT_CUSUM[1]

    def __post_init__(self) -> None:
        if self.alarm_mode not in ALARM_MODES:
            raise ValueError(f"alarm_mode must be one of {ALARM_MODES}, got {self.alarm_mode!r}")
        if self.alarm_mode != "consecutive" and self.vote_window > 0:
            raise ValueError("vote_window > 0 needs alarm_mode 'consecutive'")
        _check_params(self.alarm_mode, self.ewma_lambda, self.ewma_c, self.cusum_k, self.cusum_h)


class EvidenceAlarm:
    """Evidence-accumulating alarm statistic (ADR-0024). ``update(z)`` -> active flag."""

    def __init__(self, cfg: EventConfig):
        self.mode = cfg.alarm_mode
        self.lam, self.c = float(cfg.ewma_lambda), float(cfg.ewma_c)
        self.k, self.h = float(cfg.cusum_k), float(cfg.cusum_h)
        self.reset()

    def reset(self) -> None:
        self.stat: Optional[float] = None
        self.active = False

    def update(self, z: float) -> bool:
        if self.mode == "cusum":
            s = 0.0 if self.stat is None else self.stat
            s = min(2 * self.h, max(0.0, s + z - self.k))
            self.stat = s
            if not self.active and s >= self.h:
                self.active = True
            elif self.active and s <= 0.0:
                self.active = False
        else:
            e = z if self.stat is None else self.lam * z + (1 - self.lam) * self.stat
            self.stat = e
            if not self.active and e >= self.c:
                self.active = True
            elif self.active and e < self.c - 2.0:
                self.active = False
        return self.active


@dataclass
class EventStateMachine:
    cfg: EventConfig = field(default_factory=EventConfig)
    state: State = State.INITIALIZING
    _anom_run: int = 0
    _norm_run: int = 0
    _invalid_run: int = 0
    _last_label: Optional[str] = None
    _votes: Optional[Deque[int]] = None
    events: Deque[Event] = field(default_factory=lambda: deque(maxlen=1000))  # bounded; full log is JSONL
    _evidence: Optional[EvidenceAlarm] = None
    _p_normal: Optional[float] = None

    def update(self, r: WindowResult, p_normal: Optional[float] = None) -> Optional[Event]:
        """One window. ``p_normal``: unrounded P(normal) for the evidence statistic (ADR-0024); when None it is
        read from ``r.probs`` (the Monitor passes the unrounded value; r.probs is rounded for logging)."""
        prev = self.state
        self._p_normal = p_normal
        new, reason = self._next(r)
        if new != prev:
            ev = Event(r.t_mono, time.time(), new.value, prev.value,
                       self._last_label if new in (State.ANOMALY, State.SUSPECTED_ANOMALY) else None,
                       r.confidence, reason)
            self.state = new
            self.events.append(ev)
            return ev
        return None

    def _next(self, r: WindowResult):
        c = self.cfg
        if not r.valid:
            self._invalid_run += 1
            self._anom_run = self._norm_run = 0
            if self._votes is not None:
                self._votes.clear()
            if self._invalid_run >= c.invalid_count:
                if self._evidence is not None:  # model output untrusted across the gap: start afresh
                    self._evidence.reset()
                    self._last_label = None
                return State.SENSOR_INVALID, "validator:" + ",".join(r.issues)
            return self.state, ""
        self._invalid_run = 0
        if c.alarm_mode != "consecutive":
            new, reason = self._evidence_logic(r)
        else:
            new, reason = self._class_logic(r)
        degraded = r.latency_ms > c.latency_budget_ms
        if degraded and new in (State.NORMAL, State.UNKNOWN, State.INITIALIZING, State.DEGRADED):
            return State.DEGRADED, f"latency {r.latency_ms:.1f} ms > budget {c.latency_budget_ms:.1f} ms"
        return new, reason

    def _class_logic(self, r: WindowResult):
        c = self.cfg
        alarm = self.state in (State.ANOMALY, State.SUSPECTED_ANOMALY)
        if r.predicted == "unknown":
            if alarm:  # hold: low confidence never clears an alarm
                return self.state, ""
            self._anom_run = self._norm_run = 0
            return State.UNKNOWN, f"low confidence {r.confidence:.2f}"
        voting = c.vote_window > 0
        if voting and (self._votes is None or self._votes.maxlen != c.vote_window):
            self._votes = deque(maxlen=c.vote_window)
        if r.predicted in (c.normal_class, "idle"):  # idle = machine at rest (rule-based gate)
            self._norm_run += 1
            self._anom_run = 0
            if voting:
                self._votes.append(0)
            if self.state == State.ANOMALY and self._norm_run < c.exit_count:
                return self.state, ""
            return State.NORMAL, "normal windows"
        # anomaly class
        self._anom_run += 1
        self._norm_run = 0
        self._last_label = r.predicted
        if voting:
            self._votes.append(1)
            if sum(self._votes) >= c.vote_k or self.state == State.ANOMALY:
                return State.ANOMALY, f"{r.predicted} {sum(self._votes)}/{len(self._votes)} of last {c.vote_window}"
            return State.SUSPECTED_ANOMALY, f"{r.predicted} {sum(self._votes)}/{len(self._votes)}"
        if self._anom_run >= c.enter_count or self.state == State.ANOMALY:
            return State.ANOMALY, f"{r.predicted} x{self._anom_run}"
        return State.SUSPECTED_ANOMALY, f"{r.predicted} x{self._anom_run}"


    # ------------------------------------------------------------------ ADR-0024 evidence modes
    def _z(self, r: WindowResult) -> float:
        c = self.cfg
        if r.predicted == "idle":  # rule-based rest gate = strongest normal evidence
            return -Z_CLIP
        pn = self._p_normal if self._p_normal is not None else (r.probs or {}).get(c.normal_class)
        if pn is None or not math.isfinite(float(pn)):
            return Z_CLIP if r.predicted not in (c.normal_class, "unknown") else -Z_CLIP
        return alarm_z(float(pn))

    def _evidence_logic(self, r: WindowResult):
        c = self.cfg
        if self._evidence is None:
            self._evidence = EvidenceAlarm(c)
        ev = self._evidence
        was_active = ev.active
        active = ev.update(self._z(r))
        anomaly_window = r.predicted not in (c.normal_class, "idle", "unknown")
        if was_active and not active:  # episode over: a later episode must not inherit this label
            self._last_label = None
        if anomaly_window:
            self._last_label = r.predicted
        stat = f"{c.alarm_mode} {ev.stat:.2f}"
        if active:
            if self._last_label is None:  # entered on low-confidence windows only
                others = {k: v for k, v in (r.probs or {}).items() if k != c.normal_class}
                self._last_label = max(others, key=lambda k: others[k]) if others else "unknown"
            return State.ANOMALY, f"{self._last_label} {stat}"
        if anomaly_window:
            return State.SUSPECTED_ANOMALY, f"{r.predicted} {stat}"
        if r.predicted == "unknown":
            if self.state == State.SUSPECTED_ANOMALY:  # hold
                return self.state, ""
            return State.UNKNOWN, f"low confidence {r.confidence:.2f}"
        self._last_label = None
        return State.NORMAL, f"normal windows {stat}"


class JsonlLogger:
    """Structured JSON-lines logger (one object per line, bounded flush)."""

    def __init__(self, stream: Optional[IO[str]]):
        self.stream = stream

    def write(self, kind: str, obj) -> None:
        if self.stream is None:
            return
        rec = {"kind": kind, **(asdict(obj) if hasattr(obj, "__dataclass_fields__") else dict(obj))}
        self.stream.write(json.dumps(json_safe(rec), ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
        self.stream.flush()
