"""Continuous health index, early warning and gyro bias/drift monitor on top of per-window results.

This layer sits next to the event FSM (events.py). The FSM answers "is this window / these few
windows anomalous?"; the HealthTracker answers "how healthy has the system been over the last
tens of seconds, and is it getting worse?".

* Per-window health is median-filtered over the last 3 valid windows (a single outlier window,
  e.g. one knock, cannot move H) before the EWMA. H starts from the first real value; no warning or
  trend is evaluated during the first ``warmup_s`` seconds; dt between windows is capped at
  ``max_dt_s``. While the FSM is in SUSPECTED_ANOMALY/ANOMALY no early warning is raised.
* Health index H in [0, 100]: time-based EWMA (time constant ``tau_s``, computed from real
  ``t_mono`` deltas, so it does not depend on the window stride) of the per-window health
  ``h = 100 * P(normal)`` for valid windows. Idle windows (machine at rest, rule-based gate) count
  as h = 100. Invalid windows do not touch H (the model output is not trusted on invalid data).
* Sensor-health index S in [0, 100]: time-based EWMA of per-window data quality. An invalid window
  (hard validator issue) contributes 0; each soft issue costs 30 points (``soft_issue_weight``).
* Trend: least-squares slope of H over a sliding time horizon, in points per minute.
* EARLY_WARNING ("sağlık uyarısı"): slow-degradation indicator on the health index. Designed to fire
  before per-window predictions become persistently anomalous, but in the synthetic gradual proxy
  (training/validate_monitor.py) it fired AFTER the first ANOMALY, so no lead time is claimed:
    - level rule: H < ``warn_level`` continuously for >= ``hold_s``, or
    - trend rule: slope <= -``slope_k`` points/min while H < ``slope_h_max``.
  Cleared with hysteresis: H > warn_level + ``clear_margin`` and slope > -slope_k / 2.
  Each raise carries a human-readable reason naming the rule and the class whose probability
  contributes most to the drop (explainability).
* Gyro bias / drift (rule-based sensor health): on idle windows (machine at rest) the per-axis
  gyro mean is the gyro bias. It is tracked with a time-based EWMA; the drift rate is the
  least-squares slope of the idle-window gyro means over ``drift_horizon_s``. The flag
  ``gyro_bias_drift`` is raised when |bias| > ``bias_limit_dps`` or |drift| > ``drift_limit_dpm``.
  Assumption: an idle window really is stationary (no slow rotation); the idle gate only checks
  AC energy, so a slow constant-rate rotation would be read as bias.

Pure Python + numpy, bounded memory (all histories are decimated deques with a hard maxlen),
deterministic (no randomness, no wall clock).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .preprocessing import SOFT_ISSUES

RAD2DEG = 180.0 / math.pi


@dataclass
class HealthConfig:
    tau_s: float = 10.0                # EWMA time constant of H
    sensor_tau_s: float = 10.0         # EWMA time constant of S
    nominal_dt_s: float = 32 / 375.0   # assumed dt for the very first window (stride / rate)
    normal_class: str = "normal"
    # trend
    trend_horizon_s: float = 60.0
    trend_min_span_s: float = 15.0     # no slope until the history spans at least this long
    trend_points: int = 240            # decimation: at most one point per horizon/trend_points
    # early warning
    warn_level: float = 80.0
    hold_s: float = 5.0
    slope_k: float = 10.0              # points per minute
    slope_h_max: float = 95.0
    clear_margin: float = 5.0
    persist_count: int = 2             # health-index persistence; independent of EventConfig.enter_count (6 since ADR-0016)
    exit_count: int = 3                # = EventConfig.exit_count: normal windows needed to leave "persistent"
    warmup_s: float = 30.0             # no warning / no trend until H has seen this much valid data
    max_dt_s: float = 1.0              # cap of dt between valid windows (a gap is not evidence)
    # sensor health
    soft_issue_weight: float = 0.3
    # gyro bias / drift
    bias_tau_s: float = 5.0
    bias_max_dt_s: float = 1.0         # cap of dt between idle windows (gaps are not "evidence")
    bias_limit_dps: float = 1.0        # |bias - baseline| (baseline = first gyro_baseline_s of idle)
    bias_abs_limit_dps: float = 5.0    # absolute |bias| limit (uncalibrated MEMS offset can be several deg/s)
    gyro_baseline_s: float = 10.0
    drift_limit_dpm: float = 0.5       # deg/s per minute
    drift_horizon_s: float = 120.0
    drift_min_span_s: float = 30.0
    drift_points: int = 240
    min_idle_windows: int = 3


def _get(result: Any, name: str, default=None):
    if isinstance(result, dict):
        return result.get(name, default)
    return getattr(result, name, default)


def _alpha(dt: float, tau: float) -> float:
    if dt <= 0.0:
        return 0.0
    if tau <= 0.0:
        return 1.0
    return 1.0 - math.exp(-dt / tau)


def _ls_slope(ts: Sequence[float], ys: np.ndarray) -> np.ndarray:
    """Least-squares slope dy/dt (per second); ys is [n] or [n, k]."""
    t = np.asarray(ts, dtype=np.float64)
    t = t - t.mean()
    den = float((t * t).sum())
    if den <= 0.0:
        return np.zeros(ys.shape[1:]) if ys.ndim > 1 else np.zeros(())
    y = ys - ys.mean(axis=0)
    return (t.reshape(-1, *([1] * (ys.ndim - 1))) * y).sum(axis=0) / den


def _f(v: float) -> float:
    v = float(v)
    return v if math.isfinite(v) else 0.0


class _DecimatedHistory:
    """(t, value) history over a time horizon, at most one point per horizon/points, hard maxlen."""

    def __init__(self, horizon_s: float, points: int):
        self.horizon_s = float(horizon_s)
        self.min_dt = self.horizon_s / max(1, points)
        self.buf: Deque[Tuple[float, Any]] = deque(maxlen=points + 2)

    def add(self, t: float, v) -> bool:
        if self.buf and t - self.buf[-1][0] < self.min_dt:
            return False
        self.buf.append((t, v))
        while self.buf and t - self.buf[0][0] > self.horizon_s:
            self.buf.popleft()
        return True

    def span(self) -> float:
        return self.buf[-1][0] - self.buf[0][0] if len(self.buf) >= 2 else 0.0

    def __len__(self) -> int:
        return len(self.buf)


class HealthTracker:
    """Stateful health index / early warning / gyro bias tracker. Feed it every WindowResult."""

    def __init__(self, cfg: Optional[HealthConfig] = None):
        self.cfg = cfg or HealthConfig()
        c = self.cfg
        self.health_index = 100.0
        self.sensor_health = 100.0
        self.slope_per_min = 0.0
        self.early_warning = False
        self.reason = ""
        self.n_windows = 0
        self.n_valid = 0
        self.n_idle = 0
        self.anomaly_persistent = False
        self._anom_run = 0
        self._norm_run = 0
        self._h_recent: Deque[float] = deque(maxlen=3)  # median-of-3: one outlier window cannot move H
        self._t_first_valid: Optional[float] = None
        self._bias_baseline: Optional[np.ndarray] = None
        self._idle_time = 0.0
        self._t_h: Optional[float] = None       # last time H was updated
        self._t_s: Optional[float] = None       # last time S was updated
        self._t_last: Optional[float] = None
        self._below_since: Optional[float] = None
        self._class_ewma: Dict[str, float] = {}
        self._h_hist = _DecimatedHistory(c.trend_horizon_s, c.trend_points)
        # gyro
        self._bias: Optional[np.ndarray] = None  # rad/s, per axis
        self._t_bias: Optional[float] = None
        self._g_hist = _DecimatedHistory(c.drift_horizon_s, c.drift_points)
        self.gyro_drift_rad_s_per_min = np.zeros(3)
        self.gyro_drift_valid = False
        self.gyro_flag = False
        self.gyro_reason = ""
        self._gyro_count = 0

    # ------------------------------------------------------------------ update
    def update(self, result: Any, x: Optional[np.ndarray] = None,
               is_idle: Optional[bool] = None, fsm_state: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Consume one window result (WindowResult or dict with t_mono, predicted, probs, valid,
        issues, latency_ms). ``x`` is the raw window [N, 6] in SI units (accel m/s^2, gyro rad/s),
        only used for the gyro bias monitor on idle windows. ``is_idle`` defaults to
        ``predicted == "idle"``. Returns a transition dict when early_warning or the gyro flag
        changes, else None."""
        c = self.cfg
        t = float(_get(result, "t_mono", 0.0))
        predicted = str(_get(result, "predicted", ""))
        probs = _get(result, "probs", None) or {}
        valid = bool(_get(result, "valid", True))
        issues = list(_get(result, "issues", None) or [])
        if is_idle is None:
            is_idle = predicted == "idle"
        self.n_windows += 1
        self._t_last = t

        # --- sensor health S (always updated)
        n_soft = sum(1 for i in issues if i in SOFT_ISSUES)
        hard = (not valid) or any(i not in SOFT_ISSUES for i in issues)
        s = 0.0 if hard else 100.0 * max(0.0, 1.0 - c.soft_issue_weight * n_soft)
        dt_s = c.nominal_dt_s if self._t_s is None else t - self._t_s
        self.sensor_health += _alpha(dt_s, c.sensor_tau_s) * (s - self.sensor_health)
        if self._t_s is None or t > self._t_s:
            self._t_s = t

        # --- health index H (valid windows only)
        if valid:
            self.n_valid += 1
            if is_idle:
                self.n_idle += 1
                h = 100.0
                pvec = {c.normal_class: 1.0}
            elif probs:
                pn = float(probs.get(c.normal_class, 0.0))
                h = 100.0 * min(1.0, max(0.0, pn))
                pvec = {k: float(v) for k, v in probs.items()}
            else:
                h = 100.0 if predicted == c.normal_class else 0.0
                pvec = {c.normal_class: h / 100.0}
            self._h_recent.append(h)
            h = float(np.median(self._h_recent))
            if self._t_first_valid is None:  # start from the first real value, not from 100
                self._t_first_valid = t
                self.health_index = h
                self._class_ewma = dict(pvec)
                a = 0.0
            else:
                dt_h = min(max(t - self._t_h, 0.0), c.max_dt_s)
                a = _alpha(dt_h, c.tau_s)
            self.health_index += a * (h - self.health_index)
            for k in set(self._class_ewma) | set(pvec):
                old = self._class_ewma.get(k, 1.0 if k == c.normal_class else 0.0)
                self._class_ewma[k] = old + a * (pvec.get(k, 0.0) - old)
            if self._t_h is None or t > self._t_h:
                self._t_h = t
            # persistence of per-window anomaly predictions (mirrors the FSM enter rule);
            # "unknown" holds the counter, normal/idle resets it
            # enter after persist_count anomalous windows, leave after exit_count normal ones (FSM hysteresis)
            if predicted in (c.normal_class, "idle") or is_idle:
                self._anom_run = 0
                self._norm_run += 1
                if self._norm_run >= c.exit_count:
                    self.anomaly_persistent = False
            elif predicted != "unknown":
                self._anom_run += 1
                self._norm_run = 0
                if self._anom_run >= c.persist_count:
                    self.anomaly_persistent = True
            if fsm_state in ("ANOMALY", "SUSPECTED_ANOMALY"):
                self.anomaly_persistent = True
            warm = t - self._t_first_valid >= c.warmup_s
            if warm and self._h_hist.add(t, self.health_index):
                self._recompute_slope()

        ev = None
        if valid and self._t_first_valid is not None and t - self._t_first_valid >= c.warmup_s:
            ev = self._update_warning(t)

        # --- gyro bias / drift
        if valid and is_idle and x is not None:
            gev = self._update_gyro(t, np.asarray(x, dtype=np.float64), x_duration_s=None)
            if gev is not None:
                ev = gev if ev is None else {**ev, "gyro": gev}
        return ev

    def _recompute_slope(self) -> None:
        hist = self._h_hist
        if len(hist) < 3 or hist.span() < self.cfg.trend_min_span_s:
            self.slope_per_min = 0.0
            return
        ts = [p[0] for p in hist.buf]
        ys = np.fromiter((p[1] for p in hist.buf), dtype=np.float64, count=len(hist))
        self.slope_per_min = _f(_ls_slope(ts, ys) * 60.0)

    def _top_contributor(self) -> Tuple[str, float]:
        best, val = "", 0.0
        for k, v in self._class_ewma.items():
            if k != self.cfg.normal_class and v > val:
                best, val = k, v
        return best, val

    def _update_warning(self, t: float) -> Optional[Dict[str, Any]]:
        c = self.cfg
        H, sl = self.health_index, self.slope_per_min
        if H < c.warn_level:
            if self._below_since is None:
                self._below_since = t
        else:
            self._below_since = None
        if not self.early_warning:
            level = self._below_since is not None and t - self._below_since >= c.hold_s
            trend = sl <= -c.slope_k and H < c.slope_h_max
            if (level or trend) and not self.anomaly_persistent:
                cls, p = self._top_contributor()
                rule = (f"H {H:.1f} < {c.warn_level:.0f} for {t - self._below_since:.1f} s" if level
                        else f"H falling {sl:.1f} pts/min (H {H:.1f})")
                self.reason = f"{rule}; main contributor {cls or 'n/a'} (ewma p={p:.2f})"
                self.early_warning = True
                return {"t_mono": t, "category": "health", "state": "EARLY_WARNING", "previous": "OK",
                        "reason": self.reason, "health_index": _f(H), "slope_per_min": _f(sl)}
        elif H > c.warn_level + c.clear_margin and sl > -c.slope_k / 2.0:
            self.early_warning = False
            self.reason = f"cleared: H {H:.1f}, slope {sl:.1f} pts/min"
            return {"t_mono": t, "category": "health", "state": "OK", "previous": "EARLY_WARNING",
                    "reason": self.reason, "health_index": _f(H), "slope_per_min": _f(sl)}
        return None

    def _update_gyro(self, t: float, x: np.ndarray, x_duration_s: Optional[float] = None) -> Optional[Dict[str, Any]]:
        c = self.cfg
        if x.ndim != 2 or x.shape[1] < 6 or x.shape[0] == 0:
            return None
        g = x[:, 3:6]
        if not np.isfinite(g).all():
            return None
        m = g.mean(axis=0)
        self._gyro_count += 1
        if self._bias is None:
            self._bias = m.copy()
        else:
            dt = min(max(t - self._t_bias, 0.0), c.bias_max_dt_s)
            self._bias = self._bias + _alpha(dt, c.bias_tau_s) * (m - self._bias)
        if self._t_bias is not None:
            self._idle_time += min(max(t - self._t_bias, 0.0), c.bias_max_dt_s)
        if self._t_bias is None or t > self._t_bias:
            self._t_bias = t
        if self._bias_baseline is None and self._idle_time >= c.gyro_baseline_s:
            self._bias_baseline = self._bias.copy()  # per-device zero-rate offset (calibration)
        self._g_hist.add(t, m)
        h = self._g_hist
        if len(h) >= 3 and h.span() >= c.drift_min_span_s:
            ts = [p[0] for p in h.buf]
            ys = np.stack([p[1] for p in h.buf])
            self.gyro_drift_rad_s_per_min = _ls_slope(ts, ys) * 60.0
            self.gyro_drift_valid = True
        bias_dps = float(np.linalg.norm(self._bias)) * RAD2DEG
        rel_dps = (float(np.linalg.norm(self._bias - self._bias_baseline)) * RAD2DEG
                   if self._bias_baseline is not None else 0.0)
        drift_dpm = float(np.linalg.norm(self.gyro_drift_rad_s_per_min)) * RAD2DEG if self.gyro_drift_valid else 0.0
        enough = self._gyro_count >= c.min_idle_windows
        reasons: List[str] = []
        if enough and rel_dps > c.bias_limit_dps:
            reasons.append(f"bias change {rel_dps:.2f} deg/s > {c.bias_limit_dps:.2f} (vs. baseline)")
        if enough and bias_dps > c.bias_abs_limit_dps:
            reasons.append(f"|bias| {bias_dps:.2f} deg/s > {c.bias_abs_limit_dps:.2f}")
        if enough and self.gyro_drift_valid and drift_dpm > c.drift_limit_dpm:
            reasons.append(f"|drift| {drift_dpm:.2f} deg/s/min > {c.drift_limit_dpm:.2f}")
        flag = bool(reasons)
        changed = flag != self.gyro_flag
        self.gyro_flag = flag
        self.gyro_reason = "; ".join(reasons)
        if changed:
            return {"t_mono": t, "category": "sensor", "flag": "gyro_bias_drift", "active": flag,
                    "reason": self.gyro_reason or "gyro bias/drift back within limits"}
        return None

    # ---------------------------------------------------------------- snapshot
    def snapshot(self) -> Dict[str, Any]:
        """JSON-safe dict (plain floats/bools/strings/lists only)."""
        bias = self._bias if self._bias is not None else np.zeros(3)
        bias_dps = [_f(v * RAD2DEG) for v in bias]
        drift = self.gyro_drift_rad_s_per_min if self.gyro_drift_valid else np.zeros(3)
        cls, p = self._top_contributor()
        return {
            "health_index": _f(self.health_index),
            "sensor_health": _f(self.sensor_health),
            "slope_per_min": _f(self.slope_per_min),
            "early_warning": bool(self.early_warning),
            "reason": self.reason,
            "anomaly_persistent": bool(self.anomaly_persistent),
            "top_contributor": cls,
            "top_contributor_p": _f(p),
            "class_ewma": {k: _f(v) for k, v in sorted(self._class_ewma.items())},
            "gyro_bias_rad_s": [_f(v) for v in bias],
            "gyro_bias_dps": bias_dps,
            "gyro_bias_norm_dps": _f(float(np.linalg.norm(bias)) * RAD2DEG),
            "gyro_drift_dps_per_min": _f(float(np.linalg.norm(drift)) * RAD2DEG),
            "gyro_drift_axis_dps_per_min": [_f(v * RAD2DEG) for v in drift],
            "gyro_drift_valid": bool(self.gyro_drift_valid),
            "sensor_flags": ["gyro_bias_drift"] if self.gyro_flag else [],
            "sensor_reason": self.gyro_reason,
            "n_windows": int(self.n_windows),
            "n_valid": int(self.n_valid),
            "n_idle": int(self.n_idle),
        }


# =========================================================================== rest-state cross-sensor consistency
# ADR-0030. Opt-in (Monitor(consistency=True) or $TINY_AERO_CONSISTENCY=1 on the live/serve entry paths). It only
# reads windows the rule-based idle gate already marked as "at rest"; it never touches the classifier, the event FSM,
# the health index or any alarm. Its output is additive: a "consistency" block in the health snapshot and
# "health_event" records with category "consistency" when one of its flags changes.

CONSISTENCY_FLAGS = ("yercekimi_normu", "ivme_tutarsiz", "jiroskop_tutarsiz", "eksen_takili")
CHANNEL_NAMES = ("ax", "ay", "az", "gx", "gy", "gz")


@dataclass
class ConsistencyConfig:
    """Thresholds pre-registered in docs/adr/0030-rest-cross-sensor-consistency.md (do not tune on results)."""
    g0: float = 9.80665               # standard gravity, m/s^2
    norm_abs_tol: float = 0.03        # | |a| / g0 - 1 | above this -> yercekimi_normu
    norm_rel_tol: float = 0.02        # | |a| / n0 - 1 | (n0 = own rest baseline) above this -> yercekimi_normu
    baseline_s: float = 3.0           # idle time needed to learn n0 (gravity norm) and b0 (gyro zero-rate offset)
    gyro_tol_dps: float = 0.5         # |mean gyro - b0| above this while the accel tilt is below tilt_tol -> jiroskop
    tilt_tol_deg: float = 2.0         # gravity-direction change not explained by gyro rotation -> ivme
    enter_count: int = 2              # consecutive idle windows with the condition -> flag on
    exit_count: int = 3               # consecutive idle windows without it -> flag off
    span_max_dt_s: float = 1.0        # a larger gap between idle windows ends the idle span (tilt reference reset)
    bias_tau_s: float = 2.0           # EWMA of the gyro residual used by the bias/temperature tag
    bias_change_min_dps: float = 0.2  # below this the bias is "kararli" (stable)
    temp_min_span_c: float = 1.0      # temperature range needed before a correlation is attempted
    temp_r_min: float = 0.7           # |Pearson r| (bias axis vs temperature) for "sicaklik_iliskili"
    temp_min_dt_s: float = 1.0        # bias/temperature history: at most one point per second
    temp_points: int = 600            # ... and at most this many points (10 min)


def _consistency_from_env() -> bool:
    import os

    return os.environ.get("TINY_AERO_CONSISTENCY", "").strip() == "1"


class ConsistencyMonitor:
    """Rest-state cross-sensor consistency of the IMU (ADR-0030).

    Fed only with valid windows that the idle gate marked as rest. Per idle window x [N, 6] (SI units):

    (a) gravity norm: |mean accel| must be within ``norm_abs_tol`` of g0 and, once the own rest baseline n0 is
        learned (first ``baseline_s`` of idle time), within ``norm_rel_tol`` of n0          -> ``yercekimi_normu``
    (b) accel vs gyro over the current idle span (span = idle windows without a gap > ``span_max_dt_s``):
        tilt = angle between the gravity direction now and at span start; rot = |integral of (gyro - b0)|
        perpendicular to the span-start gravity direction (only that part can tilt gravity).
        tilt > tilt_tol + rot                                                                 -> ``ivme_tutarsiz``
        |mean gyro - b0| > gyro_tol while tilt < tilt_tol (gyro says "turning", accel says "not tilting";
        assumes the machine is really stationary, so a slow yaw would also be flagged)       -> ``jiroskop_tutarsiz``
    (d) stuck axis: one channel exactly constant over the whole window while another channel of the same sensor
        is not (a whole frozen sensor is already a hard validator issue)                      -> ``eksen_takili``
    (c) gyro bias vs die temperature (information only, never a flag): EWMA of (gyro - b0); if it moved by more
        than ``bias_change_min_dps`` the change is tagged "sicaklik_iliskili" when the axis that moved most
        correlates with temperature (|r| >= temp_r_min over >= temp_min_span_c), else "aciklanamayan".

    Flags need ``enter_count`` consecutive idle windows to turn on and ``exit_count`` to turn off. Bounded memory,
    deterministic, numpy only."""

    def __init__(self, cfg: Optional[ConsistencyConfig] = None):
        self.cfg = cfg or ConsistencyConfig()
        c = self.cfg
        self.n_idle = 0
        self.active: Dict[str, bool] = {k: False for k in CONSISTENCY_FLAGS}
        self.reasons: Dict[str, str] = {k: "" for k in CONSISTENCY_FLAGS}
        self._bad_run: Dict[str, int] = {k: 0 for k in CONSISTENCY_FLAGS}
        self._ok_run: Dict[str, int] = {k: 0 for k in CONSISTENCY_FLAGS}
        # baseline
        self._base_t = 0.0
        self._base_n_sum = 0.0
        self._base_g_sum = np.zeros(3)
        self._base_k = 0
        self.n0: Optional[float] = None
        self.b0: Optional[np.ndarray] = None
        # idle span
        self._t_last: Optional[float] = None
        self._u0: Optional[np.ndarray] = None
        self._rot = np.zeros(3)
        self.span_start: Optional[float] = None
        # last values (snapshot)
        self.last: Dict[str, Any] = {}
        # bias / temperature
        self.temp_c: Optional[float] = None
        self._bias_ewma: Optional[np.ndarray] = None
        self._t_bias: Optional[float] = None
        self._temp_hist: Deque[Tuple[float, float, np.ndarray]] = deque(maxlen=c.temp_points)

    # ---------------------------------------------------------------- update
    def update(self, t: float, x: np.ndarray, valid: bool = True, idle: bool = True,
               temp_c: Optional[float] = None) -> List[Dict[str, Any]]:
        """One window. Returns a list of flag-change records (empty almost always)."""
        if temp_c is not None and math.isfinite(float(temp_c)):
            self.temp_c = float(temp_c)
        if not (valid and idle):
            return []
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] < 6 or x.shape[0] < 2 or not np.isfinite(x[:, :6]).all():
            return []
        c = self.cfg
        t = float(t)
        self.n_idle += 1
        a = x[:, :3].mean(axis=0)
        g = x[:, 3:6].mean(axis=0)
        n = float(np.linalg.norm(a))
        # ---- idle span bookkeeping
        new_span = self._t_last is None or not (0.0 < t - self._t_last <= c.span_max_dt_s)
        if new_span:
            self._u0 = a / n if n > 0 else None
            self._rot = np.zeros(3)
            self.span_start = t
        elif self.b0 is not None:
            self._rot = self._rot + (g - self.b0) * (t - self._t_last)
        if self._t_last is not None and 0.0 < t - self._t_last <= c.span_max_dt_s and self.n0 is None:
            self._base_t += t - self._t_last
        self._t_last = t
        # ---- baseline (first baseline_s of idle time)
        if self.n0 is None:
            self._base_n_sum += n
            self._base_g_sum += g
            self._base_k += 1
            if self._base_t >= c.baseline_s:
                self.n0 = self._base_n_sum / self._base_k
                self.b0 = self._base_g_sum / self._base_k
                self._rot = np.zeros(3)  # integrate from here on with the learned offset
        # ---- (a) gravity norm
        rel_g = n / c.g0 - 1.0
        rel_0 = (n / self.n0 - 1.0) if self.n0 else 0.0
        bad = {}
        bad["yercekimi_normu"] = abs(rel_g) > c.norm_abs_tol or abs(rel_0) > c.norm_rel_tol
        # ---- (b) accel tilt vs gyro rotation
        tilt = 0.0
        if self._u0 is not None and n > 0:
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a / n, self._u0))))))
        rot_perp = self._rot - float(np.dot(self._rot, self._u0)) * self._u0 if self._u0 is not None else self._rot
        rot_deg = float(np.linalg.norm(rot_perp)) * RAD2DEG
        resid = float(np.linalg.norm(g - self.b0)) * RAD2DEG if self.b0 is not None else 0.0
        bad["ivme_tutarsiz"] = self.b0 is not None and tilt > c.tilt_tol_deg + rot_deg
        bad["jiroskop_tutarsiz"] = self.b0 is not None and resid > c.gyro_tol_dps and tilt < c.tilt_tol_deg
        # ---- (d) stuck single axis
        ptp = np.ptp(x[:, :6], axis=0)
        stuck = [CHANNEL_NAMES[i] for i in range(6)
                 if ptp[i] == 0.0 and any(ptp[j] > 0.0 for j in range(3 * (i // 3), 3 * (i // 3) + 3) if j != i)]
        bad["eksen_takili"] = bool(stuck)
        # ---- (c) bias vs temperature (information only)
        if self.b0 is not None:
            r = g - self.b0
            if self._bias_ewma is None:
                self._bias_ewma = r.copy()
            else:
                dt = min(max(t - self._t_bias, 0.0), c.span_max_dt_s)
                self._bias_ewma = self._bias_ewma + _alpha(dt, c.bias_tau_s) * (r - self._bias_ewma)
            self._t_bias = t
            if self.temp_c is not None and (not self._temp_hist or t - self._temp_hist[-1][0] >= c.temp_min_dt_s):
                self._temp_hist.append((t, self.temp_c, g.copy()))
        self.last = {"t_mono": t, "gravity_norm_g": n / c.g0, "norm_rel_baseline": rel_0, "tilt_deg": tilt,
                     "rot_perp_deg": rot_deg, "gyro_residual_dps": resid, "stuck_channels": stuck}
        reasons = {
            "yercekimi_normu": f"|a| {n / c.g0:.4f} g (taban {self.n0 / c.g0 if self.n0 else float('nan'):.4f} g)",
            "ivme_tutarsiz": f"eğim {tilt:.2f}° > {c.tilt_tol_deg:.1f}° + jiroskop dönüşü {rot_deg:.2f}°",
            "jiroskop_tutarsiz": f"jiroskop artığı {resid:.2f} °/s > {c.gyro_tol_dps:.2f}, eğim yalnızca {tilt:.2f}°",
            "eksen_takili": "sabit kanal: " + ", ".join(stuck),
        }
        out: List[Dict[str, Any]] = []
        for k in CONSISTENCY_FLAGS:
            if bad[k]:
                self._bad_run[k] += 1
                self._ok_run[k] = 0
                if not self.active[k] and self._bad_run[k] >= c.enter_count:
                    self.active[k] = True
                    self.reasons[k] = reasons[k]
                    out.append({"t_mono": t, "category": "consistency", "flag": k, "active": True,
                                "reason": reasons[k]})
                elif self.active[k]:
                    self.reasons[k] = reasons[k]
            else:
                self._ok_run[k] += 1
                self._bad_run[k] = 0
                if self.active[k] and self._ok_run[k] >= c.exit_count:
                    self.active[k] = False
                    self.reasons[k] = ""
                    out.append({"t_mono": t, "category": "consistency", "flag": k, "active": False,
                                "reason": "tutarlılık geri geldi"})
        return out

    # --------------------------------------------------------------- bias tag
    def bias_temperature(self) -> Dict[str, Any]:
        c = self.cfg
        out: Dict[str, Any] = {"tag": "yetersiz_veri", "bias_change_dps": None, "slope_dps_per_c": None,
                               "r": None, "temp_span_c": None}
        if self._bias_ewma is None:
            return out
        dev = self._bias_ewma * RAD2DEG
        change = float(np.linalg.norm(dev))
        out["bias_change_dps"] = _f(change)
        if self.temp_c is None or not self._temp_hist:
            out["tag"] = "sicaklik_yok" if change > c.bias_change_min_dps else "kararli"
            return out
        temps = np.fromiter((p[1] for p in self._temp_hist), dtype=np.float64, count=len(self._temp_hist))
        span = float(temps.max() - temps.min())
        out["temp_span_c"] = _f(span)
        if change <= c.bias_change_min_dps:
            out["tag"] = "kararli"
            return out
        if span < c.temp_min_span_c or len(temps) < 3:
            out["tag"] = "aciklanamayan"  # the bias moved while the temperature did not
            return out
        k = int(np.argmax(np.abs(dev)))
        ys = np.fromiter((p[2][k] for p in self._temp_hist), dtype=np.float64, count=len(self._temp_hist)) * RAD2DEG
        tc, yc = temps - temps.mean(), ys - ys.mean()
        den = math.sqrt(float((tc * tc).sum()) * float((yc * yc).sum()))
        r = float((tc * yc).sum()) / den if den > 0 else 0.0
        out["r"] = _f(r)
        out["slope_dps_per_c"] = _f(float((tc * yc).sum()) / float((tc * tc).sum()))
        out["tag"] = "sicaklik_iliskili" if abs(r) >= c.temp_r_min else "aciklanamayan"
        return out

    # --------------------------------------------------------------- snapshot
    def snapshot(self) -> Dict[str, Any]:
        last = self.last
        return {
            "enabled": True,
            "baseline_ready": self.n0 is not None,
            "n_idle_windows": int(self.n_idle),
            "last_idle_t": _f(last["t_mono"]) if last else None,
            "gravity_norm_g": _f(last["gravity_norm_g"]) if last else None,
            "norm_rel_baseline": _f(last["norm_rel_baseline"]) if last else None,
            "tilt_deg": _f(last["tilt_deg"]) if last else None,
            "rot_perp_deg": _f(last["rot_perp_deg"]) if last else None,
            "gyro_residual_dps": _f(last["gyro_residual_dps"]) if last else None,
            "stuck_channels": list(last.get("stuck_channels", [])) if last else [],
            "flags": [k for k in CONSISTENCY_FLAGS if self.active[k]],
            "reasons": {k: self.reasons[k] for k in CONSISTENCY_FLAGS if self.active[k]},
            "temp_c": None if self.temp_c is None else _f(self.temp_c),
            "bias_temp": self.bias_temperature(),
        }
