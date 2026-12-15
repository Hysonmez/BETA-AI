"""ADR-0030: rest-state cross-sensor consistency monitor (synthetic windows only, no recorded data)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tiny_aero.health import CONSISTENCY_FLAGS, ConsistencyConfig, ConsistencyMonitor

ROOT = Path(__file__).resolve().parents[1]
FS, W, STRIDE = 375.0, 128, 32
G = 9.80665
D2R = math.pi / 180.0


def rest_stream(n_samples, rng, bias=(0.002, -0.003, 0.001), tilt_deg=3.0):
    """Board-like rest stream: gravity mostly on -z with a small tilt, white noise above 1 LSB."""
    th = tilt_deg * D2R
    gvec = np.array([G * math.sin(th), 0.0, -G * math.cos(th)])
    x = np.zeros((n_samples, 6))
    x[:, :3] = gvec + rng.normal(0, 0.012, (n_samples, 3))
    x[:, 3:] = np.asarray(bias) + rng.normal(0, 0.0016, (n_samples, 3))
    return x


def run(cm, x, temp=None, t0=0.0, idle=None):
    """Windows of 128, stride 32, like the runtime. Returns [(window_index, t, records)]."""
    out = []
    for k, s in enumerate(range(0, len(x) - W + 1, STRIDE)):
        t = t0 + (s + W - 1) / FS
        tc = None if temp is None else float(temp[s + W - 1])
        ok = True if idle is None else bool(idle(k))
        out.append((k, t, cm.update(t, x[s:s + W], valid=True, idle=ok, temp_c=tc)))
    return out


def first_on(events, flag):
    for k, _, recs in events:
        if any(r["flag"] == flag and r["active"] for r in recs):
            return k
    return None


def first_full_window(inj):
    """Index of the first window whose samples are all at/after sample ``inj``."""
    return math.ceil(inj / STRIDE)


def test_clean_rest_has_no_flags_and_learns_baseline():
    rng = np.random.default_rng(0)
    cm = ConsistencyMonitor()
    ev = run(cm, rest_stream(int(60 * FS), rng))
    assert not any(recs for _, _, recs in ev)
    snap = cm.snapshot()
    assert snap["baseline_ready"] and snap["flags"] == [] and snap["stuck_channels"] == []
    assert abs(snap["gravity_norm_g"] - 1.0) < 0.005
    assert snap["bias_temp"]["tag"] == "kararli"
    assert set(snap) >= {"tilt_deg", "rot_perp_deg", "gyro_residual_dps", "temp_c"}


@pytest.mark.parametrize("kind", ["scale", "gyro_x", "gyro_z", "stuck_ay", "stuck_gx"])
def test_injected_faults_detected_within_three_windows(kind):
    rng = np.random.default_rng(1)
    x = rest_stream(int(20 * FS), rng)
    inj = int(8 * FS)
    expect = {"scale": "yercekimi_normu", "gyro_x": "jiroskop_tutarsiz", "gyro_z": "jiroskop_tutarsiz",
              "stuck_ay": "eksen_takili", "stuck_gx": "eksen_takili"}[kind]
    if kind == "scale":
        x[inj:, :3] *= 1.05
    elif kind.startswith("gyro"):
        x[inj:, 3 + "xyz".index(kind[-1])] += 1.0 * D2R
    else:
        ch = ("ax", "ay", "az", "gx", "gy", "gz").index(kind.split("_")[1])
        x[inj:, ch] = x[inj, ch]
    cm = ConsistencyMonitor()
    ev = run(cm, x)
    k = first_on(ev, expect)
    assert k is not None and k - first_full_window(inj) <= 2  # at most the 3rd fully faulty idle window
    assert cm.snapshot()["flags"] == [expect]


def test_tilt_without_rotation_is_accel_inconsistent_and_real_rotation_is_not():
    rng = np.random.default_rng(2)
    cm = ConsistencyMonitor()
    a = rest_stream(int(10 * FS), rng, tilt_deg=0.0)
    b = rest_stream(int(5 * FS), rng, tilt_deg=6.0)  # gravity direction jumps 6 deg, gyro says nothing
    ev = run(cm, np.concatenate([a, b]))
    assert first_on(ev, "ivme_tutarsiz") is not None

    # the same 6 deg tilt done as a real slow rotation about y (gyro sees it) -> no accel flag
    cm2 = ConsistencyMonitor()
    n_rot = int(6 * FS)
    rate = 1.0 * D2R  # 1 deg/s for 6 s
    ang = np.arange(n_rot) / FS * rate
    rot = rest_stream(n_rot, rng, tilt_deg=0.0)
    rot[:, 0] = G * np.sin(ang) + rng.normal(0, 0.012, n_rot)
    rot[:, 2] = -G * np.cos(ang) + rng.normal(0, 0.012, n_rot)
    rot[:, 4] += rate
    ev2 = run(cm2, np.concatenate([a, rot]))
    assert first_on(ev2, "ivme_tutarsiz") is None


def test_non_idle_windows_are_ignored_and_reset_the_span():
    rng = np.random.default_rng(3)
    cm = ConsistencyMonitor()
    a = rest_stream(int(10 * FS), rng, tilt_deg=0.0)
    b = rest_stream(int(10 * FS), rng, tilt_deg=20.0)  # re-placed between two rest spans
    x = np.concatenate([a, b])
    n_a = len(range(0, len(a) - W + 1, STRIDE))
    # windows that touch the re-placement are "operating" (not idle) for ~2 s
    ev = run(cm, x, idle=lambda k: not (n_a - 4 <= k <= n_a + 25))
    assert not any(recs for _, _, recs in ev)
    assert cm.update(0.0, np.full((W, 6), np.nan)) == []  # non-finite window: ignored


def test_flag_clears_after_exit_count():
    rng = np.random.default_rng(4)
    x = rest_stream(int(20 * FS), rng)
    x[int(8 * FS):int(12 * FS), 4] += 2.0 * D2R
    cm = ConsistencyMonitor()
    ev = run(cm, x)
    acts = [(r["flag"], r["active"]) for _, _, recs in ev for r in recs]
    assert acts == [("jiroskop_tutarsiz", True), ("jiroskop_tutarsiz", False)]


def test_bias_temperature_tags():
    rng = np.random.default_rng(5)
    n = int(120 * FS)
    # bias rises with temperature (0.01 deg/s per degC on x, +20 degC) -> temperature related
    temp = 40.0 + 20.0 * np.arange(n) / n
    x = rest_stream(n, rng)
    x[:, 3] += (temp - 40.0) * 0.01 * D2R * 3  # 0.6 deg/s over the run (below the gyro flag at the end? no matter)
    cm = ConsistencyMonitor()
    run(cm, x, temp=temp)
    bt = cm.snapshot()["bias_temp"]
    assert bt["tag"] == "sicaklik_iliskili" and bt["r"] > 0.9 and bt["slope_dps_per_c"] > 0

    # bias step at constant temperature -> unexplained
    x2 = rest_stream(int(30 * FS), rng)
    x2[int(10 * FS):, 5] += 1.0 * D2R
    cm2 = ConsistencyMonitor()
    run(cm2, x2, temp=np.full(len(x2), 45.0))
    assert cm2.snapshot()["bias_temp"]["tag"] == "aciklanamayan"

    # no temperature at all
    cm3 = ConsistencyMonitor()
    run(cm3, x2)
    assert cm3.snapshot()["bias_temp"]["tag"] == "sicaklik_yok" and cm3.snapshot()["temp_c"] is None


def test_config_is_the_preregistered_one():
    c = ConsistencyConfig()
    assert (c.norm_abs_tol, c.norm_rel_tol, c.baseline_s, c.gyro_tol_dps, c.tilt_tol_deg,
            c.enter_count, c.exit_count) == (0.03, 0.02, 3.0, 0.5, 2.0, 2, 3)
    assert CONSISTENCY_FLAGS == ("yercekimi_normu", "ivme_tutarsiz", "jiroskop_tutarsiz", "eksen_takili")


# ------------------------------------------------------------------ Monitor / runtime wiring (opt-in)
@pytest.fixture(scope="module")
def model():
    pytest.importorskip("onnxruntime")
    from tiny_aero.inference import OnnxModel

    if not (ROOT / "model" / "manifest.json").is_file():
        pytest.skip("no packaged model")
    return OnnxModel(ROOT / "model", backend="cpu")


def test_monitor_default_has_no_consistency(model, monkeypatch):
    from tiny_aero.monitor import Monitor

    monkeypatch.setenv("TINY_AERO_CONSISTENCY", "1")
    assert Monitor(model).consistency is None  # analysis paths ignore the environment
    assert "consistency" not in Monitor(model).snapshot()
    monkeypatch.delenv("TINY_AERO_CONSISTENCY")
    assert Monitor(model, alarm_from_env=True).consistency is None  # live path: off unless asked
    monkeypatch.setenv("TINY_AERO_CONSISTENCY", "1")
    assert Monitor(model, alarm_from_env=True).consistency is not None
    assert Monitor(model, consistency=ConsistencyConfig(gyro_tol_dps=0.7)).consistency.cfg.gyro_tol_dps == 0.7


def test_run_stream_passes_die_temperature_and_logs_snapshot(model, monkeypatch):
    import io
    import json

    from tiny_aero.contracts import SensorSample
    from tiny_aero.events import JsonlLogger
    from tiny_aero.monitor import Monitor
    from tiny_aero.runtime import run_stream

    rng = np.random.default_rng(6)
    x = rest_stream(int(8 * FS), rng)
    samples = [SensorSample(i / FS, "test", i, *map(float, x[i]), meta={"temp_c": 41.5}) for i in range(len(x))]
    buf = io.StringIO()
    mon = Monitor(model, consistency=True)
    run_stream(iter(samples), model, JsonlLogger(buf), monitor=mon, measure_e2e=False, spectrum_every_s=0)
    recs = [json.loads(line) for line in buf.getvalue().splitlines()]
    health = [r for r in recs if r["kind"] == "health"]
    assert health and "consistency" in health[-1]
    c = health[-1]["consistency"]
    assert c["temp_c"] == 41.5 and c["baseline_ready"] and c["flags"] == []
    # the classifier stream is identical with and without the consistency monitor
    buf2 = io.StringIO()
    run_stream(iter(samples), model, JsonlLogger(buf2), monitor=Monitor(model), measure_e2e=False,
               spectrum_every_s=0)
    strip = lambda b: [{k: v for k, v in json.loads(line).items() if k not in ("latency_ms", "t_wall")}  # noqa: E731
                       for line in b.getvalue().splitlines() if json.loads(line)["kind"] in ("window", "event")]
    assert strip(buf) == strip(buf2)


def test_run_stream_keeps_last_good_temperature(model):
    """A sample whose meta says temp_c=None (sensors/chain.py can emit that) must not wipe the last reading."""
    import io

    from tiny_aero.contracts import SensorSample
    from tiny_aero.events import JsonlLogger
    from tiny_aero.monitor import Monitor
    from tiny_aero.runtime import run_stream

    rng = np.random.default_rng(7)
    x = rest_stream(int(4 * FS), rng)
    samples = [SensorSample(i / FS, "test", i, *map(float, x[i]),
                            meta={"temp_c": 40.0 if i < 200 else None}) for i in range(len(x))]
    mon = Monitor(model, consistency=True)
    seen = []
    orig = mon.process

    def spy(*a, **k):
        seen.append(k.get("temp_c"))
        return orig(*a, **k)

    mon.process = spy
    run_stream(iter(samples), model, JsonlLogger(io.StringIO()), monitor=mon, measure_e2e=False, spectrum_every_s=0)
    assert seen and all(v == 40.0 for v in seen)


def test_eval_pipeline_on_synthetic_segments():
    """training/consistency_eval.py helpers on a synthetic rest stream (no recorded data is read)."""
    from training import consistency_eval as ce

    rng = np.random.default_rng(7)
    gate = ce.idle_gate()
    n = int(12 * FS)
    t = np.arange(n) / FS
    seg = [(t, rest_stream(n, rng), np.full(n, 40.0))]
    clean = ce.stream_segments(seg, gate)
    s = ce.summarize(clean)
    assert s["n_flag_onsets_total"] == 0 and s["idle_windows"] == s["windows"]
    trials = ce.injection_trials(seg, clean, gate, "synthetic")
    assert len(trials) == 10 and all(tr["evaluable"] and tr["detected"] for tr in trials)
    assert {tr["variant"] for tr in trials} >= {"scale", "gyro_z", "stuck_gx"}


def test_board_script_syntax_and_time_limit():
    import subprocess

    sh = ROOT / "scripts" / "board_consistency_check.sh"
    assert subprocess.run(["bash", "-n", str(sh)]).returncode == 0
    r = subprocess.run(["bash", str(sh), "--seconds", "900"], capture_output=True, text=True)
    assert r.returncode == 2 and "10 dk" in r.stderr  # refuses runs beyond the 10 min board budget
    text = sh.read_text(encoding="utf-8")
    assert "SİMÜLASYON" in text and "/boot" in text
    # board-script conventions: hard timeout, output handed back to the sudo user, no leaked dry-run switch,
    # OZET.md label taken from ozet.json "simulated" (not from the --dry-run flag)
    assert "timeout -k 10 600" in text and 'chown -R "$SUDO_USER"' in text
    assert "unset TINY_AERO_DRY_RUN" in text and "simulated" in text
    helper = (ROOT / "scripts" / "consistency_board.py").read_text(encoding="utf-8")
    assert "# source=" in helper and "SIMULATED" in helper
