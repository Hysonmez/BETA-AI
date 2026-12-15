"""ADR-0029: software sensor-fault injection into the live stream (freeze, dropout, saturate, gyro drift).

Uses the simulated ICM-20948 behind the real driver (SimClock). Every injected sample is simulated data and must be
labelled as such (source '+inject', meta 'simule'). The end-to-end test uses a SHORTENED timeline (and a shortened
drift horizon); the pre-registered full timeline is run by scripts/sensor_fault_gate.py simulate / the board script.
"""

import importlib.util
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tiny_aero.preprocessing import StreamWindower, ValidatorConfig, validate_window
from tiny_aero.sensors.icm20948_spi import Icm20948Config, Icm20948Provider, divider_for_rate
from tiny_aero.stimulus import (DROPOUT_EVERY, DROPOUT_FIRST_DROP, DROPOUT_SHORT_DROP, FAULTS,
                                GYRO_DRIFT_DPS_PER_S, INJECT_KINDS, SATURATE_ACCEL_Z, STIMULUS_KINDS,
                                InjectingProvider, StimulusControl, StimulusSpec, parse_spec)
from training.sim_icm import SimClock, SimIcm20948

TEAM = Path(__file__).resolve().parents[1]
FS = 375.0
PER = 1.0 / FS


def _gate():
    spec = importlib.util.spec_from_file_location("sensor_fault_gate", TEAM / "scripts" / "sensor_fault_gate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _injector(kind="inject-freeze", allow_faults=True):
    clock = SimClock()
    sim = SimIcm20948(clock, seed=3)
    prov = Icm20948Provider(Icm20948Config(sample_rate_div=divider_for_rate(FS)), transport=sim, clock=clock,
                            sleep=clock.sleep, settle_sleep=clock.sleep)
    box = {"text": "off"}
    ctl = StimulusControl("/x", poll_s=0.0, reader=lambda _p: box["text"], allow_faults=allow_faults)
    return InjectingProvider(prov, ctl, kind=kind), box


# ------------------------------------------------------------------------------------------- control language
def test_fault_commands_only_in_injection_runs():
    for f in FAULTS:
        assert parse_spec(f"on {f}", allow_faults=True) == StimulusSpec("on", fault=f)
        assert parse_spec(f"on:{f} # 12", allow_faults=True).label() == f"on:{f}"
        with pytest.raises(ValueError):
            parse_spec(f"on {f}")  # a self-test run never accepts a fault name
    with pytest.raises(ValueError):
        parse_spec("on melt", allow_faults=True)
    assert parse_spec("on", allow_faults=True).label() == "on"
    c = StimulusControl("/x", poll_s=0.0, reader=lambda _p: "on freeze")
    assert c.active(1.0) is False and c.last_error  # self-test control: ignored, stays off
    assert set(INJECT_KINDS) >= {f"inject-{f}" for f in FAULTS} and set(INJECT_KINDS) <= set(STIMULUS_KINDS)


def test_cli_and_script_accept_fault_kinds(tmp_path):
    from tiny_aero.cli import build_parser

    for k in INJECT_KINDS:
        assert build_parser().parse_args(["live", "--stimulus", k]).stimulus == k
    script = TEAM / "scripts" / "stimulus.sh"
    ctl = tmp_path / "ctl"
    ctl.write_text("off\n")
    env = {"TINY_AERO_STIMULUS_CONTROL": str(ctl), "PATH": "/usr/bin:/bin"}
    for f in FAULTS:
        assert subprocess.run(["bash", str(script), "on", f], env=env, capture_output=True).returncode == 0
        assert parse_spec(ctl.read_text(), allow_faults=True) == StimulusSpec("on", fault=f)
    assert subprocess.run(["bash", str(script), "on", "melt"], env=env, capture_output=True).returncode == 2
    assert subprocess.run(["bash", str(script), "on"], env=env, capture_output=True).returncode == 0
    assert parse_spec(ctl.read_text()) == StimulusSpec("on")


# --------------------------------------------------------------------------------------------- sample level
def _collect(kind, n_before=50, n_on=200, cmd=None):
    inj, box = _injector(kind)
    with inj:
        before = [inj.read() for _ in range(n_before)]
        box["text"] = cmd or "on"
        on = [inj.read() for _ in range(n_on)]
        box["text"] = "off"
        after = [inj.read() for _ in range(20)]
    return inj, before, on, after


def test_every_injected_sample_is_labelled_simulated():
    for kind in INJECT_KINDS:
        inj, before, on, after = _collect(kind)
        assert inj.source_id.endswith("+inject")
        assert all(s.source == inj.source_id for s in before + on + after)
        assert all(s.meta["injected"] and s.meta["simule"] and s.meta["fault"] == kind for s in on)
        assert not any((s.meta or {}).get("simule") for s in before + after)


def test_freeze_repeats_last_real_sample_and_time_advances():
    _, before, on, after = _collect("inject-freeze")
    ref = before[-1].vector()
    assert all(s.vector() == ref for s in on)
    t = [s.t_mono for s in on]
    assert all(b - a == pytest.approx(PER, rel=1e-3) for a, b in zip(t, t[1:]))
    assert after[1].vector() != ref  # real data again
    x = np.asarray([s.vector() for s in before[-100:] + on[:28]], dtype=np.float32)
    assert {"frozen_accel", "frozen_gyro"} <= set(validate_window(None, x).issues)  # 28 repeats >= 25


def test_dropout_long_gap_resets_buffer_then_short_gaps_flag_timestamp_gap():
    inj, before, on, after = _collect("inject-dropout", n_on=120)
    t = np.array([s.t_mono for s in before[-1:] + on])
    gaps = np.diff(t) / PER
    assert gaps[0] == pytest.approx(DROPOUT_FIRST_DROP + 1, abs=1e-3) and gaps[0] > 5  # > max_dt
    short = np.flatnonzero(gaps[1:] > 1.5) + 1
    assert len(short) >= 3 and np.allclose(gaps[short], DROPOUT_SHORT_DROP + 1, atol=1e-3)
    assert np.all(np.diff(short) == DROPOUT_EVERY)
    assert 3 < DROPOUT_SHORT_DROP + 1 <= 5  # validator gap (> 3 periods) but no windower reset (> 5 periods)
    w = StreamWindower(window=128, stride=32, max_dt=5 * PER)
    for s in before + on:
        w.push(s)
    assert w.resets == 1
    tw = np.array([s.t_mono for s in on[:128]])
    xw = np.asarray([s.vector() for s in on[:128]], dtype=np.float32)
    rep = validate_window(tw, xw, ValidatorConfig(sample_rate_hz=FS))
    assert "timestamp_gap" in rep.issues and not rep.ok
    assert inj.injected_drops == DROPOUT_FIRST_DROP + DROPOUT_SHORT_DROP * len(short)


def test_saturate_clips_accel_z_to_full_scale_code():
    _, before, on, after = _collect("inject-saturate")
    assert all(s.az == SATURATE_ACCEL_Z for s in on)
    assert SATURATE_ACCEL_Z >= ValidatorConfig().accel_limit
    assert all(s.ax == pytest.approx(s.ax) for s in on) and len({s.ax for s in on}) > 10  # x keeps real noise
    x = np.asarray([s.vector() for s in on[:128]], dtype=np.float32)
    rep = validate_window(None, x)
    assert "saturation" in rep.issues and rep.ok  # soft finding: window stays valid
    assert "frozen_accel" not in rep.issues


def test_gyro_drift_is_a_ramp_on_gyro_x():
    _, before, on, after = _collect("inject-gyro-drift", n_on=750)
    base = np.mean([s.gx for s in before])
    dt = on[-1].t_mono - on[0].t_mono
    slope = (np.mean([s.gx for s in on[-50:]]) - np.mean([s.gx for s in on[:50]])) / (dt - 49 * PER)
    assert math.degrees(slope) == pytest.approx(GYRO_DRIFT_DPS_PER_S, rel=0.1)
    assert abs(np.mean([s.gx for s in after[5:]]) - base) < math.radians(0.3)  # bias gone when off


def test_on_fault_command_overrides_kind():
    inj, before, on, after = _collect("inject-vibration", cmd="on saturate")
    assert all(s.az == SATURATE_ACCEL_Z and s.meta["fault"] == "inject-saturate" for s in on)


# ----------------------------------------------------------------------------------------- runtime labels
def _plain_run(tmp_path, inject):
    pytest.importorskip("onnxruntime")
    from tiny_aero.events import JsonlLogger
    from tiny_aero.inference import OnnxModel, default_model_dir
    from tiny_aero.runtime import run_stream

    model = OnnxModel(default_model_dir(), backend="cpu")
    inj, box = _injector()
    prov = inj if inject else inj.inner
    p = tmp_path / ("inj.jsonl" if inject else "plain.jsonl")
    with open(p, "w") as fh, prov:
        run_stream(prov, model, JsonlLogger(fh), max_windows=20, measure_e2e=False, spectrum_every_s=0)
    return [json.loads(line) for line in open(p)]


def test_default_live_records_unchanged_without_injection(tmp_path):
    recs = _plain_run(tmp_path, inject=False)
    wins = [r for r in recs if r["kind"] == "window"]
    assert wins and all("simule" not in w and "inject_samples" not in w for w in wins)
    assert not any(r["kind"] in ("window_reset", "stimulus") for r in recs)


def test_injection_run_windows_carry_simule_field(tmp_path):
    recs = _plain_run(tmp_path, inject=True)
    wins = [r for r in recs if r["kind"] == "window"]
    assert wins and all(w["simule"] is False and w["inject_samples"] == 0 for w in wins)
    st = [r for r in recs if r["kind"] == "stimulus"]
    assert st and st[0]["simule"] is True and st[0]["mode"] == "off"


# ------------------------------------------------------------------------------------------------ the gate
SHORT_HORIZON = 20.0


def _short(gate):
    from tiny_aero.inference import default_model_dir
    from tiny_aero.monitor import load_health_config

    hc = load_health_config(default_model_dir())
    hc.drift_horizon_s, hc.drift_min_span_s = SHORT_HORIZON, 5.0
    p = gate.params()
    p.update(drift_horizon_s=SHORT_HORIZON, rest_s=12.0)
    p["clear_s"] = SHORT_HORIZON + p["window_s"] + 2 * p["stride_s"]
    plan = [(16, "off"), (1.5, "on freeze"), (3, "off"), (1.5, "on dropout"), (3, "off"), (1.5, "on saturate"),
            (3, "off"), (12, "on gyro-drift"), (p["clear_s"] + 12 + 2, "off")]
    return hc, p, plan


@pytest.fixture(scope="module")
def short_run(tmp_path_factory):
    pytest.importorskip("onnxruntime")
    gate = _gate()
    hc, p, plan = _short(gate)
    out = tmp_path_factory.mktemp("faults") / "short.jsonl"
    info = gate.simulate(str(out), plan=plan, health_cfg=hc)
    recs, bad = gate.read_log(str(out))
    return gate, p, recs, bad, info


def test_short_timeline_passes_gate(short_run):
    gate, p, recs, bad, info = short_run
    assert bad == 0 and info["injected_drops"] > DROPOUT_FIRST_DROP
    res = gate.score(recs, p)
    assert res["karar"] == "GEÇTİ", json.dumps(res, ensure_ascii=False)[:2000]
    assert res["kaynak"].startswith("dryrun-sim:") and res["kart_olcumu"] is False
    k1 = res["K1"]
    assert k1["freeze"]["frozen_pencere"] in (1, 2) and k1["dropout"]["tampon_sifirlama_t"] is not None
    assert k1["gyro-drift"]["bayrak_t"] <= k1["gyro-drift"]["sinir_t"]
    assert all(d["donus_penceresi"] <= 3 for d in res["K2"].values())


def test_gate_fails_on_missing_fault_or_labels_or_rest_alarm(short_run):
    gate, p, recs, _bad, _info = short_run
    no_sat = [r for r in recs if not (r.get("kind") == "stimulus" and r.get("mode") == "on:saturate")]
    assert gate.score(no_sat, p)["karar"] == "KALDI"
    starts = [r["t_mono"] for r in recs if r.get("kind") == "stimulus" and r.get("active")]
    unl = [dict(r, simule=False) if r.get("kind") == "window" and starts[0] + 0.1 < r["t_mono"] < starts[0] + 1.0
           else r for r in recs]
    res = gate.score(unl, p)
    assert res["karar"] == "KALDI" and not res["K4"]["gecti"]
    t_bad = starts[0] - 5.0
    alarm = [dict(r, valid=False, issues=["frozen_accel"]) if r.get("kind") == "window"
             and abs(r["t_mono"] - t_bad) < 0.05 else r for r in recs]
    res = gate.score(alarm, p)
    assert res["karar"] == "KALDI" and res["K3"]["once"]["alarmlar"]["gecersiz_pencere"] >= 1
    gyro_at_rest = recs + [{"kind": "health_event", "t_mono": t_bad, "category": "sensor",
                            "flag": "gyro_bias_drift", "active": True}]
    assert gate.score(gyro_at_rest, p)["K3"]["once"]["gecti"] is False
    no_frozen = [dict(r, issues=[i for i in r["issues"] if not i.startswith("frozen")])
                 if r.get("kind") == "window" else r for r in recs]
    assert gate.score(no_frozen, p)["K1"]["freeze"]["gecti"] is False


def test_preregistered_timeline_and_parameters():
    gate = _gate()
    p = gate.params()
    plan = gate.timeline(p)
    assert [c for _, c in plan] == ["off", "on freeze", "off", "on dropout", "off", "on saturate", "off",
                                    "on gyro-drift", "off"]
    assert plan[0][0] >= p["rest_s"] + 1.0 and p["rest_s"] == 120.0
    assert p["gyro_T_s"] == pytest.approx(5.0 + 128 / FS + 32 / FS)
    assert p["gyro_cross_s"] == pytest.approx(5.0)
    assert dict((c, d) for d, c in plan)["on gyro-drift"] >= p["gyro_cross_s"] + p["gyro_T_s"]
    assert plan[-1][0] >= p["clear_s"] + p["rest_s"] and p["clear_s"] == pytest.approx(120.0 + (128 + 64) / FS)
    total = sum(d for d, _ in plan)
    assert total + 10 + 120 <= 15 * 60  # timeline + live slack + generous TIDL/model start-up: board budget


def test_board_script_usage_and_rules():
    sh = TEAM / "scripts" / "board_sensor_fault_check.sh"
    r = subprocess.run(["bash", str(sh), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "ADR-0029" in r.stdout and "--dry-run" in r.stdout and "15 dk" in r.stdout
    assert "SİMÜLASYON VERİSİ" in r.stdout
    assert subprocess.run(["bash", str(sh), "--nope"], capture_output=True, text=True).returncode == 2
    text = sh.read_text()
    assert "/boot" in text and "sensor_ariza" in text and "dryrun" in text and "rm -f \"$CTL\"" in text
    low = text.lower()
    assert "claude" not in low and "anthropic" not in low


def test_dropout_logs_real_activation_instant_before_first_delivered_sample():
    _, before, on, _after = _collect("inject-dropout", n_on=40)
    t_on = on[0].meta["fault_t_on"]
    # the first skipped sample is one period after the last delivered one; the label rides on the sample after the gap
    assert t_on == pytest.approx(before[-1].t_mono + PER, rel=1e-6)
    assert on[0].t_mono - t_on == pytest.approx(DROPOUT_FIRST_DROP * PER, rel=1e-3)
    assert all(s.meta["fault_t_on"] == t_on for s in on)
    _, _b, fr, _a = _collect("inject-freeze", n_on=5)
    assert fr[0].meta["fault_t_on"] == fr[0].t_mono


def test_score_reports_dropout_start_shift_informationally(short_run):
    gate, p, recs, _bad, _info = short_run
    st = [r for r in recs if r.get("kind") == "stimulus" and r.get("mode") == "on:dropout"]
    assert st and st[0]["fault_t_on"] < st[0]["t_mono"]
    sim = next(r for r in recs if r.get("kind") == "simulation")
    assert sim["git"] and sim["utc"].endswith("Z")
    res = gate.score(recs, p)
    d = res["K1"]["dropout"]
    assert d["baslangic_kaymasi_s"] == pytest.approx(DROPOUT_FIRST_DROP * PER, rel=1e-3)
    old = [{k: v for k, v in r.items() if k != "fault_t_on"} for r in recs]  # logs from before this field
    res_old = gate.score(old, p)
    assert "gercek_baslangic_t" not in res_old["K1"]["dropout"]
    for r in (res, res_old):  # verdict does not depend on the informational field
        r["K1"]["dropout"].pop("gercek_baslangic_t", None)
        r["K1"]["dropout"].pop("baslangic_kaymasi_s", None)
    assert res == res_old


def test_board_script_stops_before_live_run_when_environment_check_fails(tmp_path):
    sh = TEAM / "scripts" / "board_sensor_fault_check.sh"
    text = sh.read_text()
    assert '"| ortam | tamam |"' in text and "pkill -P" in text and "TINY_AERO_GIT_SHA" in text
    import os
    if os.geteuid() == 0 or Path("/dev/spidev0.3").exists():
        pytest.skip("board-like host")
    env = dict(os.environ, TINY_AERO_BOARD_OUT=str(tmp_path))
    r = subprocess.run(["bash", str(sh)], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 1 and "canlı koşu başlatılmadı" in r.stderr
    assert not (tmp_path / "sensor_ariza" / "ariza.jsonl").exists()
