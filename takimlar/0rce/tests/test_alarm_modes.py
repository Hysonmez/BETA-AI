"""ADR-0024: evidence-accumulating alarm modes (EWMA / CUSUM) and the opt-in learn-and-monitor CUSUM.

Runtime parity: the runtime EventStateMachine flags must equal training.alarm_oof.flags_ewma / flags_cusum exactly on
the same probability streams, and DeviceAnomalyMonitor(rule="cusum") must equal training.baseline_threshold.cusum.
No test here loads a test flight.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tiny_aero.events import (ALARM_MODE_ENV, EventConfig, EventStateMachine, State, WindowResult, alarm_z,
                              parse_alarm_mode)
from tiny_aero.preprocessing import ValidationReport

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["normal", "abnormal_vibration", "impact_or_shock"]


def _wr(label, p=None, valid=True, t=0.0, conf=0.9):
    probs = {} if p is None else {c: float(v) for c, v in zip(CLASSES, p)}
    return WindowResult(t_mono=t, source="x", predicted=label, confidence=conf, probs=probs, valid=valid,
                        issues=[] if valid else ["gap"], latency_ms=0.1, backend="cpu", model_version="m")


def _streams(n_streams=12, n=300, seed=7):
    """Probability streams with healthy stretches, intermittent faults and sustained faults (argmax varies)."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n_streams):
        logits = rng.normal(0, 1.5, (n, 3))
        logits[:, 0] += 2.0
        for _ in range(rng.integers(1, 4)):  # fault bursts of random length and strength
            a = int(rng.integers(0, n - 10))
            b = min(n, a + int(rng.integers(3, 80)))
            logits[a:b, 1 + (k % 2)] += rng.uniform(1.0, 6.0)
        e = np.exp(logits - logits.max(1, keepdims=True))
        p = e / e.sum(1, keepdims=True)
        if k == 0:
            p[5] = [1.0, 0.0, 0.0]  # exact 0/1 probabilities hit the clips
            p[6] = [0.0, 1.0, 0.0]
        out.append((np.arange(n) * 32 / 375.0, p))
    return out


# --------------------------------------------------------------------------- statistic definition


def test_alarm_z_definition_and_clips():
    assert alarm_z(0.5) == 0.0
    assert alarm_z(0.0) == 6.0 and alarm_z(1.0) == -6.0
    for p in (1e-4, 0.01, 0.2, 0.7, 0.999):
        assert alarm_z(p) == pytest.approx(min(max(math.log((1 - p) / p), -6), 6), abs=1e-15)


def test_offline_zscore_is_the_runtime_function():
    pytest.importorskip("scipy")
    from training.alarm_oof import zscore

    _, p = _streams(1)[0]
    z = zscore(p)
    assert z.tolist() == [alarm_z(v) for v in p[:, 0]]
    pn = np.clip(p[:, 0], 1e-9, 1 - 1e-9)  # ADR-0020 numpy formula: same values up to rounding
    assert np.allclose(z, np.clip(np.log((1 - pn) / pn), -6, 6), atol=1e-12, rtol=0)


# --------------------------------------------------------------------------- runtime parity (acceptance)


@pytest.mark.parametrize("family", ["ewma", "cusum"])
def test_runtime_flags_equal_offline_flags_on_whole_grid(family):
    pytest.importorskip("scipy")
    from training.alarm_oof import CUSUM, EWMA, flags_cusum, flags_ewma, flags_fsm, runtime_cfg

    grid = EWMA if family == "ewma" else CUSUM
    for t, p in _streams():
        z = np.array([alarm_z(v) for v in p[:, 0]])
        for a, b in grid:
            ref = flags_ewma(z, a, b) if family == "ewma" else flags_cusum(z, a, b)
            rt = flags_fsm(p, t, runtime_cfg((family, a, b)))
            assert np.array_equal(ref, rt), (family, a, b)


def test_consecutive_default_unchanged_by_runtime_cfg():
    pytest.importorskip("scipy")
    from training.alarm_oof import flags_fsm, runtime_cfg

    assert EventConfig().alarm_mode == "consecutive"
    assert EventConfig().enter_count == 6 and EventConfig().exit_count == 3
    t, p = _streams(1)[0]
    a = flags_fsm(p, t, runtime_cfg(("consecutive", 6, 3)))
    b = flags_fsm(p, t, EventConfig(latency_budget_ms=1e9))
    assert np.array_equal(a, b)


def test_p_normal_argument_overrides_rounded_probs():
    """The Monitor passes the unrounded P(normal); r.probs (rounded for the log) is only the fallback."""
    cfg = EventConfig(alarm_mode="cusum", cusum_k=0.0, cusum_h=1.0)
    a, b = EventStateMachine(cfg), EventStateMachine(cfg)
    a.update(_wr("normal", [0.5, 0.5, 0.0]), p_normal=0.4)
    b.update(_wr("normal", [0.5, 0.5, 0.0]))
    assert a._evidence.stat == pytest.approx(alarm_z(0.4)) and b._evidence.stat == 0.0


# --------------------------------------------------------------------------- window-type rules (ADR-0024 md. 1)


def _cusum_sm(h=4.0, k=0.0):
    return EventStateMachine(EventConfig(alarm_mode="cusum", cusum_k=k, cusum_h=h, latency_budget_ms=1e9))


def test_states_follow_statistic():
    sm = _cusum_sm(h=4.0)
    bad = [0.05, 0.9, 0.05]  # z = logit(0.95) ~ 2.94
    sm.update(_wr("abnormal_vibration", bad))
    assert sm.state == State.SUSPECTED_ANOMALY
    sm.update(_wr("abnormal_vibration", bad))
    assert sm.state == State.ANOMALY  # S ~ 5.9 >= 4
    ev = sm.events[-1]
    assert ev.label == "abnormal_vibration"
    for _ in range(3):
        sm.update(_wr("normal", [0.9, 0.05, 0.05]))  # z ~ -2.2 each: S ~ 5.9 -> 3.7 -> 1.5 -> 0
    assert sm.state == State.NORMAL


def test_idle_counts_as_strongest_normal_evidence():
    sm = _cusum_sm(h=4.0)
    for _ in range(3):
        sm.update(_wr("impact_or_shock", [0.0, 0.0, 1.0]))
    assert sm.state == State.ANOMALY and sm._evidence.stat == 8.0  # capped at 2h
    sm.update(_wr("idle", [0.0, 0.0, 1.0]))  # model output ignored at rest: z = -6
    assert sm._evidence.stat == 2.0 and sm.state == State.ANOMALY
    sm.update(_wr("idle", [0.0, 0.0, 1.0]))
    assert sm.state == State.NORMAL


def test_invalid_windows_freeze_then_reset_on_sensor_invalid():
    sm = _cusum_sm(h=4.0)
    sm.update(_wr("abnormal_vibration", [0.05, 0.9, 0.05]))
    s1 = sm._evidence.stat
    sm.update(_wr("abnormal_vibration", [0.05, 0.9, 0.05], valid=False))  # one glitch: frozen, state held
    assert sm._evidence.stat == s1 and sm.state == State.SUSPECTED_ANOMALY
    sm.update(_wr("abnormal_vibration", [0.05, 0.9, 0.05], valid=False))  # invalid_count = 2 -> SENSOR_INVALID
    assert sm.state == State.SENSOR_INVALID and sm._evidence.stat is None and not sm._evidence.active
    sm.update(_wr("normal", [0.99, 0.005, 0.005]))
    assert sm.state == State.NORMAL


def test_unknown_windows_update_statistic_and_hold_suspected():
    sm = _cusum_sm(h=10.0)
    sm.update(_wr("abnormal_vibration", [0.2, 0.7, 0.1]))
    assert sm.state == State.SUSPECTED_ANOMALY
    s1 = sm._evidence.stat
    sm.update(_wr("unknown", [0.4, 0.35, 0.25], conf=0.4))
    assert sm.state == State.SUSPECTED_ANOMALY and sm._evidence.stat == pytest.approx(s1 + alarm_z(0.4))
    fresh = _cusum_sm(h=10.0)
    fresh.update(_wr("unknown", [0.4, 0.35, 0.25], conf=0.4))
    assert fresh.state == State.UNKNOWN


def test_alarm_entered_on_unknown_windows_gets_a_label():
    sm = _cusum_sm(h=1.0)
    sm.update(_wr("unknown", [0.2, 0.5, 0.3], conf=0.5))  # z = logit(0.8) ~ 1.39 >= 1
    assert sm.state == State.ANOMALY and sm.events[-1].label == "abnormal_vibration"


def test_missing_probabilities_fall_back_to_label():
    sm = _cusum_sm(h=6.0)
    sm.update(_wr("abnormal_vibration"))
    assert sm.state == State.ANOMALY
    sm.update(_wr("normal"))
    assert sm.state == State.NORMAL


def test_ewma_hysteresis():
    sm = EventStateMachine(EventConfig(alarm_mode="ewma", ewma_lambda=0.5, ewma_c=0.0, latency_budget_ms=1e9))
    sm.update(_wr("normal", [0.9, 0.05, 0.05]))  # E0 = z0 ~ -2.2
    sm.update(_wr("abnormal_vibration", [0.01, 0.98, 0.01]))  # E ~ 1.2 >= 0 -> ANOMALY
    assert sm.state == State.ANOMALY
    sm.update(_wr("normal", [0.7, 0.2, 0.1]))  # E ~ 0.17: above c - 2, stays
    assert sm.state == State.ANOMALY
    sm.update(_wr("normal", [0.99, 0.005, 0.005]))  # E ~ -2.2 < -2 -> exit
    assert sm.state == State.NORMAL


def test_degraded_still_flags_in_evidence_mode():
    sm = EventStateMachine(EventConfig(alarm_mode="ewma", latency_budget_ms=1.0))
    r = _wr("normal", [0.99, 0.005, 0.005])
    r.latency_ms = 5.0
    sm.update(r)
    assert sm.state == State.DEGRADED


# --------------------------------------------------------------------------- configuration


def test_parse_alarm_mode():
    assert parse_alarm_mode(None) == {} and parse_alarm_mode("  ") == {}
    assert parse_alarm_mode("consecutive") == {"alarm_mode": "consecutive"}
    assert parse_alarm_mode("EWMA") == {"alarm_mode": "ewma"}
    assert parse_alarm_mode("ewma:0.2,-1") == {"alarm_mode": "ewma", "ewma_lambda": 0.2, "ewma_c": -1.0}
    assert parse_alarm_mode("cusum:1,8") == {"alarm_mode": "cusum", "cusum_k": 1.0, "cusum_h": 8.0}
    for bad in ("ewm", "cusum:1", "cusum:a,b", "consecutive:1,2", "ewma:0,1", "ewma:1.5,0", "cusum:1,0",
                "cusum:nan,2"):
        with pytest.raises(ValueError):
            parse_alarm_mode(bad)


def test_event_config_validation():
    with pytest.raises(ValueError):
        EventConfig(alarm_mode="median")
    with pytest.raises(ValueError):
        EventConfig(alarm_mode="ewma", vote_window=8, vote_k=5)
    with pytest.raises(ValueError):
        EventConfig(alarm_mode="cusum", cusum_h=-1.0)


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("onnxruntime")
    from tiny_aero.inference import OnnxModel

    if not (ROOT / "model" / "manifest.json").is_file():
        pytest.skip("no packaged model")
    return OnnxModel(ROOT / "model", backend="cpu")


def test_monitor_mode_from_env_and_argument(model, monkeypatch):
    from tiny_aero.monitor import Monitor

    monkeypatch.delenv(ALARM_MODE_ENV, raising=False)
    assert Monitor(model).fsm.cfg.alarm_mode == "consecutive"
    monkeypatch.setenv(ALARM_MODE_ENV, "cusum:1,8")
    m = Monitor(model)
    assert (m.fsm.cfg.alarm_mode, m.fsm.cfg.cusum_k, m.fsm.cfg.cusum_h) == ("cusum", 1.0, 8.0)
    assert m.fsm.cfg.latency_budget_ms == pytest.approx(1000.0 * 32 / model.manifest.sample_rate_hz)
    assert Monitor(model, alarm_mode="ewma").fsm.cfg.alarm_mode == "ewma"  # argument beats environment
    assert Monitor(model, event_cfg=EventConfig()).fsm.cfg.alarm_mode == "consecutive"  # explicit config wins
    monkeypatch.setenv(ALARM_MODE_ENV, "typo")
    with pytest.raises(ValueError):
        Monitor(model)


def test_monitor_feeds_unrounded_p_normal(model, monkeypatch):
    from tiny_aero.inference import softmax
    from tiny_aero.monitor import Monitor
    from tiny_aero.preprocessing import to_input_tensor

    monkeypatch.delenv(ALARM_MODE_ENV, raising=False)
    mon = Monitor(model, alarm_mode="ewma", explain_alarms=False)
    seen = []
    orig = mon.fsm.update
    mon.fsm.update = lambda r, p_normal=None: (seen.append(p_normal), orig(r, p_normal=p_normal))[1]
    rng = np.random.default_rng(1)
    W = model.manifest.window
    x = np.zeros((W, 6), np.float32)
    x[:, 2] = 9.80665
    x += rng.normal(0, 0.3, x.shape).astype(np.float32)
    r, _ = mon.process(1.0, x, ValidationReport(True, [], {}), "test")
    m = model.manifest
    p = softmax(model.outputs(to_input_tensor(x, model.mean, model.std, m.accel_dc_removal))[model.output_names[0]])[0]
    assert seen == [float(p[list(m.classes).index(m.normal_class)])]
    snap = mon.snapshot()
    assert snap["alarm_rule"]["mode"] == "ewma" and snap["alarm_rule"]["stat"] is not None
    assert "alarm_rule" not in Monitor(model).snapshot()  # default snapshot unchanged


def test_service_config_keys(tmp_path):
    from tiny_aero.service import ConfigError, load_config

    c = load_config(None)
    assert c["alarm_mode"] is None and c["device_alarm"] is None
    good = tmp_path / "c.json"
    good.write_text(json.dumps({"alarm_mode": "ewma:0.1,-1", "device_alarm": "cusum"}))
    c = load_config(str(good))
    assert c["alarm_mode"] == "ewma:0.1,-1" and c["device_alarm"] == "cusum"
    for bad in ({"alarm_mode": "fast"}, {"alarm_mode": 3}, {"device_alarm": "cusum:1"}, {"device_alarm": "x"}):
        p = tmp_path / "b.json"
        p.write_text(json.dumps(bad))
        with pytest.raises(ConfigError):
            load_config(str(p))


# --------------------------------------------------------------------------- learn-and-monitor CUSUM (opt-in)


class _StubBaseline:
    """Minimal DeviceBaseline stand-in: the 'feature' is the score itself."""

    def __init__(self, q=2.0, mult=1.5):
        self.train_quantile_score = q
        self.threshold = q * mult
        self.multiplier = mult
        self.kind = "bands"

    def score(self, f):
        return float(np.asarray(f).reshape(-1)[0])

    def default_feature_fn(self):
        return lambda x: x


def test_device_cusum_parity_with_offline_function():
    pytest.importorskip("scipy")
    from tiny_aero.baseline import DeviceAnomalyMonitor
    from training.baseline_threshold import cusum

    rng = np.random.default_rng(3)
    for trial in range(20):
        sc = list(np.exp(rng.normal(0.4, 0.8, 400)))
        for i in rng.integers(0, 400, 40):
            sc[int(i)] = None  # ignored windows (invalid / idle)
        a, b = int(rng.integers(0, 380)), 0
        b = a + int(rng.integers(5, 60))
        for i in range(a, min(b, 400)):
            if sc[i] is not None:
                sc[i] *= 4.0  # a fault burst
        for kappa, h in ((0.5, 2.0), (1.0, 5.0), (1.5, 10.0)):
            bl = _StubBaseline()
            mon = DeviceAnomalyMonitor(bl, feature_fn=lambda f: f, rule="cusum", cusum_k=kappa, cusum_h=h)
            flags, starts = [], []
            for i, v in enumerate(sc):
                r = mon.update_features(None if v is None else np.array([v]))
                if r.score is not None:
                    flags.append(mon.active)
                if r.change == "start":
                    starts.append(i)
            ref = cusum([None if v is None else float(np.log(max(v, 1e-12) / 2.0)) for v in sc], kappa, h)
            assert (mon.episodes, flags) == (ref[0], ref[1]), (trial, kappa, h)
            assert (starts[0] if starts else None) == ref[2]


def test_device_rule_default_and_parsing(monkeypatch):
    from tiny_aero.baseline import DEVICE_ALARM_ENV, DeviceAnomalyMonitor, device_alarm_from_env, parse_device_alarm

    bl = _StubBaseline()
    mon = DeviceAnomalyMonitor(bl, feature_fn=lambda f: f)
    assert mon.rule == "threshold" and mon.k == 4 and "rule" not in mon.snapshot()
    assert parse_device_alarm("cusum:0.5,2") == {"rule": "cusum", "cusum_k": 0.5, "cusum_h": 2.0}
    for bad in ("cusum:1", "threshold:1,2", "median"):
        with pytest.raises(ValueError):
            parse_device_alarm(bad)
    with pytest.raises(ValueError):
        DeviceAnomalyMonitor(bl, rule="cusum", cusum_h=0.0)
    monkeypatch.setenv(DEVICE_ALARM_ENV, "cusum")
    assert device_alarm_from_env() == {"rule": "cusum"}
    cm = DeviceAnomalyMonitor(bl, feature_fn=lambda f: f, **device_alarm_from_env())
    for _ in range(3):
        res = cm.update_features(np.array([20.0]))  # ln(20/2) - 0.5 ~ 1.8 per window -> S >= 2 on window 2
    assert cm.active and cm.episodes == 1 and cm.snapshot()["rule"] == "cusum"
    rec = cm.event_record(0.0, type(res)(1.0, True, "start", 0.5), x=None)
    assert rec["rule"]["name"] == "cusum"


def test_device_cusum_q_fallback_for_old_files():
    from tiny_aero.baseline import DeviceAnomalyMonitor

    bl = _StubBaseline(q=2.0, mult=1.5)
    bl.train_quantile_score = None
    assert DeviceAnomalyMonitor(bl, rule="cusum").q_ref == pytest.approx(2.0)


# --------------------------------------------------------------------------- one-shot test runner guards


def test_evidence_test_refuses_without_passing_rule(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    import training.alarm_persistence as ap

    monkeypatch.setattr(ap, "ADR24_OOF", tmp_path / "alarm_kanit_oof.json")
    monkeypatch.setattr(ap, "ADR24_TEST", tmp_path / "alarm_kanit_test.json")
    loaded = []
    monkeypatch.setattr(ap, "evidence_test", lambda oof: loaded.append(oof) or 0)  # never touches test flights here
    assert ap.main(["evidence-test"]) == 2  # no OOF result yet
    base = {"protocol": "docs/adr/0024-evidence-accumulating-alarm.md", "test_flights_used": False,
            "rule_passed": False, "chosen": None}
    ap.ADR24_OOF.write_text(json.dumps(base))
    assert ap.main(["evidence-test"]) == 2  # rule did not pass
    ap.ADR24_OOF.write_text(json.dumps({**base, "test_flights_used": True, "rule_passed": True,
                                        "chosen": {"family": "ewma", "p1": 0.1, "p2": -1.0}}))
    assert ap.main(["evidence-test"]) == 2  # not a test-free OOF result
    ap.ADR24_OOF.write_text(json.dumps({**base, "rule_passed": True, "chosen": {"family": "ewma", "p1": 0.1, "p2": -1.0}}))
    ap.ADR24_TEST.write_text("{}")
    assert ap.main(["evidence-test"]) == 2  # already run once
    ap.ADR24_TEST.unlink()
    assert ap.main(["evidence-test"]) == 0 and len(loaded) == 1


def test_adr24_event_cfg():
    pytest.importorskip("scipy")
    from training.alarm_persistence import adr24_event_cfg

    c = adr24_event_cfg({"family": "cusum", "p1": 2.0, "p2": 16})
    assert (c.alarm_mode, c.cusum_k, c.cusum_h) == ("cusum", 2.0, 16.0)
    assert adr24_event_cfg({"family": "consecutive", "p1": 8, "p2": 3}).enter_count == 8
    assert adr24_event_cfg({"family": "vote", "p1": 5, "p2": 8}).vote_window == 8
    assert adr24_event_cfg({"family": "ewma", "p1": 0.2, "p2": 0.0}).ewma_lambda == 0.2


def test_lomo_run_dir_depends_on_seed():
    from training.rigour_common import LOMO_RUNS, LOMO_RUNS_ADR0022, lomo_run_dir

    assert lomo_run_dir("M1", 1) == LOMO_RUNS / "M1_s1"
    assert lomo_run_dir("M3", 2) == LOMO_RUNS_ADR0022 / "M3_s2"
    assert lomo_run_dir("M6", 3) == LOMO_RUNS_ADR0022 / "M6_s3"


def test_optin_defaults_match_the_committed_adr0024_result():
    """ADR-0024 md. 5: parameterless 'ewma' / 'cusum' use the values recorded in the committed OOF result."""
    from tiny_aero.events import DEFAULT_CUSUM, DEFAULT_EWMA

    p = ROOT / "benchmarks" / "dogrulama_2026-12-16" / "alarm_kanit_oof.json"
    if not p.is_file():
        pytest.skip("ADR-0024 result not present")
    res = json.loads(p.read_text())
    assert res["test_flights_used"] is False and res["runtime_parity"]["identical"]
    opt = res["optin_parameters"]
    assert DEFAULT_EWMA == (opt["ewma"]["p1"], opt["ewma"]["p2"])
    assert DEFAULT_CUSUM == (opt["cusum"]["p1"], opt["cusum"]["p2"])
    if not res["rule_passed"]:  # the default may change only after a passed rule and a confirmed test (md. 4)
        assert EventConfig().alarm_mode == "consecutive" and EventConfig().enter_count == 6
