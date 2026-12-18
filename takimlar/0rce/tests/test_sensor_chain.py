"""Software sensor chain copying the training filter (ADR-0023): coefficients, streaming == batch filtering,
decimation phase, label / validity / timestamp pass-through, driver registers, 1125 Hz FIFO on the simulator, CLI
plumbing and the emulation's software stage. Simulator and synthetic data only; NOT a board measurement. No test
here reads the official test set."""

from __future__ import annotations

import math
import random
import types

import numpy as np
import pytest

from tiny_aero.contracts import VALID_ACCEL, VALID_ALL, SensorSample
from tiny_aero.preprocessing import validate_window
from tiny_aero.sensors import icm20948_spi as icm
from tiny_aero.sensors.base import SensorProvider
from tiny_aero.sensors.chain import (CHAIN_SPECS, CHAINS, ChainFilter, ChainSpec, SensorChainProvider,
                                     butter2_lowpass)
from tiny_aero.sensors.icm20948_spi import Icm20948Provider
from tiny_aero.sensors.sim_icm20948 import SimClock, SimIcm20948

scipy_signal = pytest.importorskip("scipy.signal")
STRICT = {"timestamp_gap", "excessive_jitter", "out_of_order_or_duplicate"}


def _stream(n, fs, seed=0):
    """Random-walk + tones + noise, 6 channels, gravity on az."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    x = rng.normal(0, 0.3, (n, 6)) + np.cumsum(rng.normal(0, 0.01, (n, 6)), axis=0)
    x += np.sin(2 * np.pi * 30 * t)[:, None] * np.array([1, 0.5, 0.2, 0.1, 0.05, 0.02])
    x += np.sin(2 * np.pi * 100 * t)[:, None] * 0.5
    x[:, 2] -= 9.80665
    return t, x


def _batch(x, spec, fs):
    """Reference: scipy lfilter over the whole stream, steady-state start, newest sample of each group kept."""
    out = np.empty_like(x)
    for sl, fc in ((slice(0, 3), spec.accel_hz), (slice(3, 6), spec.gyro_hz)):
        b, a = butter2_lowpass(fc, fs)
        zi = scipy_signal.lfilter_zi(b, a)
        out[:, sl], _ = scipy_signal.lfilter(b, a, x[:, sl], axis=0, zi=zi[:, None] * x[0:1, sl])
    d = spec.decimation
    return out[d - 1::d]


# ------------------------------------------------------------------------------------------- filter design
@pytest.mark.parametrize("fc,fs", [(20.0, 1125.0), (46.0, 1125.0), (20.0, 375.0), (46.0, 375.0), (100.0, 1000.0)])
def test_biquad_coefficients_match_scipy_butter(fc, fs):
    b, a = butter2_lowpass(fc, fs)
    bs, as_ = scipy_signal.butter(2, fc / (fs / 2))
    np.testing.assert_allclose(b, bs, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(a, as_, rtol=1e-12, atol=1e-15)
    assert math.isclose(sum(b) / sum(a), 1.0, rel_tol=1e-12)  # DC gain 1
    w, h = scipy_signal.freqz(b, a, worN=[fc], fs=fs)
    assert math.isclose(abs(h[0]), 1 / math.sqrt(2), rel_tol=1e-9)  # -3 dB at the cutoff (pre-warped)


def test_biquad_rejects_cutoff_outside_nyquist():
    with pytest.raises(ValueError):
        butter2_lowpass(600.0, 1125.0)
    with pytest.raises(ValueError):
        butter2_lowpass(0.0, 375.0)


def test_chain_specs():
    assert CHAINS == ("dlpf", "ardupilot-375", "ardupilot-1125") and set(CHAIN_SPECS) == set(CHAINS[1:])
    s1, s3 = CHAIN_SPECS["ardupilot-1125"], CHAIN_SPECS["ardupilot-375"]
    assert (s1.accel_dlpf, s1.gyro_dlpf, s1.sample_rate_div, s1.decimation) == (7, 7, 0, 3)
    assert (s3.accel_dlpf, s3.gyro_dlpf, s3.sample_rate_div, s3.decimation) == (2, 2, 2, 1)
    assert s1.chip_rate_hz == 1125.0 and s1.output_rate_hz == 375.0 and s3.output_rate_hz == 375.0
    assert (s1.accel_hz, s1.gyro_hz) == (20.0, 46.0)
    cfg = s1.chip_config()
    assert cfg.read_mode == "fifo" and cfg.odr_hz == 1125.0 and cfg.accel_dlpf == 7


# ------------------------------------------------------------------------------------------- streaming == batch
@pytest.mark.parametrize("name", ["ardupilot-1125", "ardupilot-375"])
def test_block_by_block_equals_lfilter_over_whole_stream(name):
    spec = CHAIN_SPECS[name]
    fs = spec.chip_rate_hz
    t, x = _stream(3000, fs)
    want = _batch(x, spec, fs)
    rng = random.Random(3)
    for trial in range(3):  # several random block splits (FIFO bursts of 1..50 samples)
        f = ChainFilter(spec, fs)
        got, i = [], 0
        while i < len(x):
            k = rng.randint(1, 50)
            for j in range(i, min(i + k, len(x))):
                r = f.push(float(t[j]), x[j].tolist(), VALID_ALL, None)
                if r is not None:
                    got.append(r)
            i += k
        assert len(got) == len(want)
        np.testing.assert_allclose(np.array([g[1] for g in got]), want, rtol=1e-10, atol=1e-10)
        # decimation phase: output = newest sample of each group, with its timestamp
        d = spec.decimation
        np.testing.assert_array_equal([g[0] for g in got], t[d - 1::d])


def test_steady_state_start_has_no_transient():
    f = ChainFilter(CHAIN_SPECS["ardupilot-1125"], 1125.0)
    x0 = [0.1, -0.2, -9.80665, 0.01, 0.02, -0.03]
    outs = [f.push(i / 1125.0, x0, VALID_ALL, None) for i in range(300)]
    ys = np.array([o[1] for o in outs if o is not None])
    np.testing.assert_allclose(ys, np.tile(x0, (len(ys), 1)), rtol=1e-12, atol=1e-12)


def test_step_response_matches_analytic_butterworth():
    """Unit step after a steady start: the chain output equals scipy's step response of the same biquad."""
    spec = CHAIN_SPECS["ardupilot-375"]
    f = ChainFilter(spec, 375.0)
    f.push(0.0, [0.0] * 6, VALID_ALL, None)
    ys = np.array([f.push((i + 1) / 375.0, [1.0] * 6, VALID_ALL, None)[1] for i in range(200)])
    b, a = butter2_lowpass(20.0, 375.0)
    np.testing.assert_allclose(ys[:, 0], scipy_signal.lfilter(b, a, np.ones(200)), atol=1e-12)
    b, a = butter2_lowpass(46.0, 375.0)
    np.testing.assert_allclose(ys[:, 3], scipy_signal.lfilter(b, a, np.ones(200)), atol=1e-12)


# ------------------------------------------------------------------------------------------- labels / validity
def test_labels_validity_and_markers_pass_through_decimation():
    spec = CHAIN_SPECS["ardupilot-1125"]
    f = ChainFilter(spec, 1125.0)
    p = 1 / 1125.0
    x = [0.0, 0.0, -9.8, 0.0, 0.0, 0.0]
    metas = [{"stimulus": 0, "stimulus_mode": "off"}, {"stimulus": 1, "stimulus_mode": "square:8Hz", "saturated": True},
             {"stimulus": 1, "stimulus_mode": "square:8Hz"}]
    valids = [VALID_ALL, VALID_ALL & ~VALID_ACCEL, VALID_ALL]
    outs = [f.push(i * p, x, valids[i], metas[i]) for i in range(3)]
    assert outs[0] is None and outs[1] is None
    t, y, valid, meta = outs[2]
    assert t == 2 * p
    assert valid == VALID_ALL & ~VALID_ACCEL  # AND over the group
    assert meta["stimulus"] == 1 and meta["stimulus_mode"] == "square:8Hz"  # label of the kept (newest) sample
    assert meta["saturated"] is True  # marker of an older sample is carried
    assert metas[2] == {"stimulus": 1, "stimulus_mode": "square:8Hz"}  # caller's dict not modified


def test_fifo_reset_and_gap_restart_the_filter_and_the_decimation_phase():
    spec = CHAIN_SPECS["ardupilot-1125"]
    f = ChainFilter(spec, 1125.0)
    p = 1 / 1125.0
    out = []
    for i in range(10):  # 3 complete groups + 1 pending sample
        r = f.push(i * p, [float(i)] * 6, VALID_ALL, None)
        if r:
            out.append(r)
    assert len(out) == 3
    # FIFO reset marker: pending sample dropped, filter restarts at the new level (no ringing from the old state)
    t0 = 20 * p
    rs = [f.push(t0 + k * p, [5.0] * 6, VALID_ALL, {"fifo_reset": "overflow", "fifo_lost": 9} if k == 0 else {})
          for k in range(3)]
    assert rs[0] is None and rs[1] is None
    t, y, valid, meta = rs[2]
    assert t == pytest.approx(t0 + 2 * p) and y == pytest.approx([5.0] * 6, abs=1e-12)
    assert meta["chain_reset"] == "fifo_reset" and meta["fifo_reset"] == "overflow" and meta["fifo_lost"] == 9
    assert f.partial_dropped == 1 and f.resets == 1
    # plain timestamp gap (> 1.5 periods) without a marker: same restart
    t1 = t0 + 10 * p
    rs = [f.push(t1 + k * p, [-1.0] * 6, VALID_ALL, None) for k in range(3)]
    assert rs[2][1] == pytest.approx([-1.0] * 6, abs=1e-12) and rs[2][3]["chain_reset"] == "gap"
    assert f.resets == 2 and f.resets_by_reason == {"gap": 1, "fifo_reset": 1, "invalid_sample": 0}


def test_timestamp_reanchor_without_lost_frames_is_not_a_gap():
    """A forward timeline correction of the driver (meta timestamp_reanchor, no FIFO reset / lost frames): the FIFO
    frames are contiguous, so the filter keeps running and its output equals lfilter over the samples."""
    spec = CHAIN_SPECS["ardupilot-1125"]
    fs = 1125.0
    _, x = _stream(900, fs, seed=4)
    t = np.arange(900) / fs
    t[400:] += 10 / fs  # forward re-anchor jump of 10 periods at sample 400
    f = ChainFilter(spec, fs)
    out = []
    for i in range(900):
        r = f.push(float(t[i]), list(x[i]), VALID_ALL, {"timestamp_reanchor": True} if i == 400 else None)
        if r:
            out.append(r)
    assert f.resets == 0 and f.reanchor_continued == 1 and f.partial_dropped == 0
    assert not any("chain_reset" in m for _, _, _, m in out)
    np.testing.assert_allclose(np.array([y for _, y, _, _ in out]), _batch(x, spec, fs), rtol=1e-9, atol=1e-9)
    # the same jump WITH lost frames is a real gap
    f2 = ChainFilter(spec, fs)
    for i in range(900):
        f2.push(float(t[i]), list(x[i]), VALID_ALL, {"timestamp_reanchor": True, "fifo_lost": 3} if i == 400 else None)
    assert f2.resets == 1 and f2.resets_by_reason["fifo_reset"] == 1 and f2.reanchor_continued == 0
    # and a plain jump without the driver's marker stays a gap
    f3 = ChainFilter(spec, fs)
    for i in range(900):
        f3.push(float(t[i]), list(x[i]), VALID_ALL, None)
    assert f3.resets_by_reason["gap"] == 1


def test_invalid_sample_never_enters_the_filter_state():
    spec = CHAIN_SPECS["ardupilot-375"]
    f = ChainFilter(spec, 375.0)
    p = 1 / 375.0
    for i in range(50):
        f.push(i * p, [1.0] * 6, VALID_ALL, None)
    t, y, valid, meta = f.push(50 * p, [0.0] * 6, 0, {"bus_suspect": True})  # dead-bus frame
    assert valid == 0 and y == [0.0] * 6 and meta["bus_suspect"]
    t, y, valid, meta = f.push(51 * p, [1.0] * 6, VALID_ALL, None)
    assert valid == VALID_ALL and y == pytest.approx([1.0] * 6, abs=1e-12)  # restarted at steady state
    assert f.resets == 1


# ------------------------------------------------------------------------------------------- driver + simulator
@pytest.mark.parametrize("name,gyro_cfg1,accel_cfg,div", [("ardupilot-1125", 0x3F, 0x3D, 0),
                                                          ("ardupilot-375", 0x17, 0x15, 2)])
def test_register_values_in_the_simulated_register_map(name, gyro_cfg1, accel_cfg, div):
    clock = SimClock()
    sim = SimIcm20948(clock, seed=1)
    prov = Icm20948Provider(CHAIN_SPECS[name].chip_config(), transport=sim, clock=clock, sleep=clock.sleep,
                            settle_sleep=clock.sleep)
    with prov:
        r2 = sim.regs[2]
        # GYRO_CONFIG_1 = DLPFCFG << 3 | FS_SEL(2000 dps = 3) << 1 | FCHOICE; ACCEL_CONFIG: FS_SEL(8 g = 2)
        assert r2[icm.REG_B2_GYRO_CONFIG_1] == gyro_cfg1 and r2[icm.REG_B2_ACCEL_CONFIG] == accel_cfg
        assert r2[icm.REG_B2_GYRO_SMPLRT_DIV] == div and r2[icm.REG_B2_ACCEL_SMPLRT_DIV_2] == div
        assert r2[icm.REG_B2_ACCEL_SMPLRT_DIV_1] == 0 and r2[icm.REG_B2_ODR_ALIGN_EN] == 1
        r0 = sim.regs[0]
        assert r0[icm.REG_USER_CTRL] & icm.USER_CTRL_FIFO_EN
        assert r0[icm.REG_FIFO_EN_2] == icm.FIFO_EN_2_ACCEL | icm.FIFO_EN_2_GYRO_XYZ
        assert prov.read() is not None
    # the default (dlpf) chain is unchanged: DLPFCFG 4 / 3, divider 2
    d = icm.Icm20948Config()
    assert (d.accel_dlpf, d.gyro_dlpf, d.sample_rate_div, d.read_mode) == (4, 3, 2, "poll")


def _chain_on_sim(name, seconds, jitter=None, seed=1, stimulus=None):
    clock = SimClock()
    sim = SimIcm20948(clock, seed=seed, odr_hz=None, phase=0.37)  # chip clock = 1125 / (1 + div)
    sleep = clock.sleep if jitter is None else (lambda dt: clock.sleep(dt + jitter()))
    inner = Icm20948Provider(CHAIN_SPECS[name].chip_config(), transport=sim, clock=clock, sleep=sleep,
                             settle_sleep=clock.sleep, stimulus=stimulus)
    prov = SensorChainProvider(inner, CHAIN_SPECS[name])
    n = int(seconds * 375)
    with prov:
        got = [prov.read() for _ in range(n)]
    return prov, inner, sim, got


def _window_issues(samples, window=128, stride=32):
    t = np.array([s.t_mono for s in samples])
    x = np.array([s.vector() for s in samples])
    return [set(validate_window(t[i:i + window], x[i:i + window]).issues) for i in range(0, len(t) - window + 1,
                                                                                      stride)]


@pytest.mark.parametrize("name", ["ardupilot-1125", "ardupilot-375"])
def test_fifo_chain_on_simulator_no_overflow_and_375hz_output(name):
    prov, inner, sim, got = _chain_on_sim(name, 6.0)
    assert all(s is not None for s in got)
    assert sim.fifo_overflows == 0 and inner.stats.fifo_resets == 0 and inner.stats.dropped == 0
    assert inner.stats.read_errors == 0 and prov.stats.dropped == 0
    assert prov.source_id == f"icm20948-spi+chain-{name}" and prov.nominal_rate_hz == 375.0 and prov.is_live
    d = CHAIN_SPECS[name].decimation
    ss = prov.sensor_stats.as_dict()  # the real sensor's counters + the chain's own
    assert {k: ss[k] for k in inner.stats.as_dict()} == inner.stats.as_dict()
    assert prov.sensor_stats.fifo_resets == inner.stats.fifo_resets
    assert ss["startup_flushes"] == 0 and ss["chain_reanchor_continued"] == 0 and ss["chain_partial_dropped"] == 0
    assert ss["chain_resets_gap"] == ss["chain_resets_fifo_reset"] == ss["chain_resets_invalid_sample"] == 0
    # a burst is read ahead: at most one FIFO burst beyond the output
    assert len(got) * d <= inner.stats.samples < len(got) * d + icm.FIFO_MAX_FRAMES
    dt = np.diff([s.t_mono for s in got])
    assert np.median(dt) == pytest.approx(1 / 375.0, rel=1e-3)
    assert [s.seq for s in got] == list(range(len(got)))
    assert all(s.valid == VALID_ALL for s in got)
    assert prov.bursts < inner.stats.samples / 4  # one FIFO burst (8 frames per drain) at a time, not per sample
    assert not any(STRICT & i for i in _window_issues(got))
    az = np.array([s.az for s in got])
    assert np.mean(az) == pytest.approx(9.80665, abs=0.05)  # simulator: +1 g on z


def test_1125hz_fifo_survives_host_jitter_on_simulator():
    """Host wake-ups late by 0-4 ms (uniform), 1125 Hz chip: the 42-frame FIFO (37 ms) never overflows."""
    rng = random.Random(5)
    prov, inner, sim, got = _chain_on_sim("ardupilot-1125", 6.0, jitter=lambda: rng.uniform(0.0, 0.004))
    assert sim.fifo_overflows == 0 and inner.stats.fifo_resets == 0 and inner.stats.dropped == 0
    assert not any(STRICT & i for i in _window_issues(got))


def test_1125hz_fifo_stall_longer_than_fifo_shows_as_gap_and_restarts_the_chain():
    calls = {"n": 0}

    def jitter():
        calls["n"] += 1
        return 0.080 if calls["n"] == 200 else 0.0  # one 80 ms stall > 37 ms FIFO depth at 1125 Hz

    prov, inner, sim, got = _chain_on_sim("ardupilot-1125", 4.0, jitter=jitter)
    assert inner.stats.fifo_resets >= 1
    assert any((s.meta or {}).get("chain_reset") == "fifo_reset" for s in got)
    assert any("timestamp_gap" in i for i in _window_issues(got))


def test_forward_timestamp_reanchor_does_not_restart_the_chain_on_simulator():
    """Chip clock 4 % slow (1080 Hz instead of 1125 Hz): the driver re-anchors its timeline forward (beyond the
    bounded slew). No frame is lost, so the chain must not restart (before the fix: 64 'gap' restarts in 20 s)."""
    clock = SimClock()
    sim = SimIcm20948(clock, seed=1, odr_hz=1080.0, phase=0.37)
    inner = Icm20948Provider(CHAIN_SPECS["ardupilot-1125"].chip_config(), transport=sim, clock=clock,
                             sleep=clock.sleep, settle_sleep=clock.sleep)
    prov = SensorChainProvider(inner, CHAIN_SPECS["ardupilot-1125"])
    with prov:
        got = [prov.read() for _ in range(375 * 20)]
        ss = prov.sensor_stats.as_dict()
    assert inner.stats.timestamp_reanchors > 10 and inner.stats.fifo_resets == 0 and inner.stats.dropped == 0
    assert prov.filter.resets == 0 and prov.filter.partial_dropped == 0 and prov.stats.dropped == 0
    assert not any("chain_reset" in (s.meta or {}) for s in got)
    assert ss["chain_reanchor_continued"] > 10 and ss["chain_resets_gap"] == 0
    assert ss["timestamp_reanchors"] == inner.stats.timestamp_reanchors


def test_selftest_labels_survive_the_chain_on_simulator():
    from tiny_aero.stimulus import StimulusControl

    box = {"text": "off"}
    ctl = StimulusControl("/x", poll_s=0.05, reader=lambda _p: box["text"])
    clock = SimClock()
    sim = SimIcm20948(clock, seed=2, phase=0.37, st_accel_mg=400.0, st_gyro_dps=100.0)
    inner = Icm20948Provider(CHAIN_SPECS["ardupilot-1125"].chip_config(), transport=sim, clock=clock,
                             sleep=clock.sleep, settle_sleep=clock.sleep, stimulus=ctl)
    prov = SensorChainProvider(inner, CHAIN_SPECS["ardupilot-1125"])
    out = []
    with prov:
        for i in range(1500):
            if i == 300:
                box["text"] = "on"
            out.append(prov.read())
    assert prov.source_id == "icm20948-spi+selftest+chain-ardupilot-1125"
    lab = np.array([s.meta["stimulus"] for s in out])
    assert lab[:250].sum() == 0 and lab[-500:].all()
    ax = np.array([s.ax for s in out])
    assert np.mean(ax[-300:]) - np.mean(ax[:250]) == pytest.approx(0.4 * 9.80665, rel=0.1)  # response passes


class _ListProvider(SensorProvider):
    def __init__(self, samples, rate):
        super().__init__("synthetic", rate, is_live=False)
        self._it = iter(samples)

    def _open(self):
        pass

    def _close(self):
        pass

    def _next_sample(self):
        return next(self._it, None)


def test_wrapper_on_a_provider_without_fifo_bursts():
    spec = ChainSpec("t", accel_dlpf=7, gyro_dlpf=7, sample_rate_div=0, decimation=3)
    t, x = _stream(900, 1125.0, seed=4)
    src = [SensorSample(float(t[i]), "synthetic", i, *x[i].tolist()) for i in range(len(t))]
    prov = SensorChainProvider(_ListProvider(src, 1125.0), spec)
    with prov:
        got = list(prov)
    np.testing.assert_allclose(np.array([s.vector() for s in got]), _batch(x, spec, 1125.0), atol=1e-10)
    assert not prov.is_live and prov.source_id == "synthetic+chain-t" and len(got) == 300


# ------------------------------------------------------------------------------------------- emulation stage
@pytest.mark.parametrize("name", ["ardupilot-1125", "ardupilot-375"])
def test_emulation_software_stage_equals_runtime_chain(name):
    from training.dlpf_sweep import software_stage

    spec = CHAIN_SPECS[name]
    fs = spec.chip_rate_hz
    t, x = _stream(384, fs, seed=9)
    want = software_stage(x[None], spec, fs)[0]
    f = ChainFilter(spec, fs)
    got = [r[1] for r in (f.push(float(t[i]), x[i].tolist(), VALID_ALL, None) for i in range(len(t))) if r]
    np.testing.assert_allclose(np.array(got), want, rtol=1e-10, atol=1e-10)


def test_emulation_chain_shapes_and_determinism():
    from training.dlpf_sweep import chain_software

    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (4, 128, 6)).astype(np.float32)
    for name in ("ardupilot-1125", "ardupilot-375"):
        a = chain_software(x, name, np.random.default_rng(7))
        b = chain_software(x, name, np.random.default_rng(7))
        assert a.shape == x.shape and a.dtype == np.float32 and np.array_equal(a, b)


# ------------------------------------------------------------------------------------------- CLI plumbing
def test_cli_sensor_chain_resolution(monkeypatch):
    from tiny_aero import cli

    monkeypatch.delenv(cli.SENSOR_CHAIN_ENV, raising=False)
    assert cli.sensor_chain(types.SimpleNamespace()) == "dlpf"  # default unchanged until the board check
    monkeypatch.setenv(cli.SENSOR_CHAIN_ENV, "ardupilot-375")
    assert cli.sensor_chain(types.SimpleNamespace(sensor_chain=None)) == "ardupilot-375"
    assert cli.sensor_chain(types.SimpleNamespace(sensor_chain="dlpf")) == "dlpf"  # flag beats env
    monkeypatch.setenv(cli.SENSOR_CHAIN_ENV, "butterworth")
    with pytest.raises(SystemExit):
        cli.sensor_chain(types.SimpleNamespace())


def test_cli_parsers_accept_sensor_chain():
    from tiny_aero import cli

    ap = cli.build_parser()
    for argv in (["live", "--sensor-chain", "ardupilot-1125"], ["record", "--out", "x.csv", "--sensor-chain",
                                                                "ardupilot-1125"],
                 ["learn", "--sensor-chain", "ardupilot-1125"]):
        assert ap.parse_args(argv).sensor_chain == "ardupilot-1125"
    assert ap.parse_args(["live"]).sensor_chain is None
    with pytest.raises(SystemExit):
        ap.parse_args(["live", "--sensor-chain", "fir"])


def test_cli_make_live_source_builds_the_chain(monkeypatch, capsys):
    from tiny_aero import cli

    monkeypatch.setenv("TINY_AERO_DRY_RUN", "1")
    monkeypatch.delenv(cli.IMU_READ_MODE_ENV, raising=False)
    monkeypatch.delenv(cli.SENSOR_CHAIN_ENV, raising=False)
    a = types.SimpleNamespace(device="/dev/null", spi_hz=1_000_000, imu_read_mode=None, sensor_chain="ardupilot-1125")
    prov = cli.make_live_source(375.0, a)
    assert isinstance(prov, SensorChainProvider) and prov.nominal_rate_hz == 375.0
    assert prov.inner.config.read_mode == "fifo" and prov.inner.config.sample_rate_div == 0
    assert prov.inner.config.accel_dlpf == 7 and prov.source_id.startswith(cli.DRY_RUN_PREFIX)
    assert prov.source_id.endswith("+chain-ardupilot-1125")
    err = capsys.readouterr().err
    assert "sensor chain: ardupilot-1125" in err and "NOT yet verified on the O1" in err
    with prov:
        assert prov.read() is not None
    # a requested poll mode is overridden with a warning (the chains are FIFO-only)
    a.imu_read_mode = "poll"
    prov = cli.make_live_source(375.0, a)
    assert prov.inner.config.read_mode == "fifo" and "poll overridden" in capsys.readouterr().err
    # the chain's output rate must match the model rate
    with pytest.raises(SystemExit, match="375.00 Hz"):
        cli.make_live_source(100.0, a)
    # the environment variable reaches callers without the flag (serve, unchanged scripts)
    monkeypatch.setenv(cli.SENSOR_CHAIN_ENV, "ardupilot-375")
    prov = cli.make_live_source(375.0, types.SimpleNamespace(device="/dev/null", spi_hz=1_000_000,
                                                             imu_read_mode="poll"))
    assert prov.source_id.endswith("+chain-ardupilot-375") and prov.inner.config.accel_dlpf == 2
    # default: the dlpf path (on-chip DLPF), polled (ADR-0034 KALDI kept poll the default)
    monkeypatch.delenv(cli.SENSOR_CHAIN_ENV)
    prov = cli.make_live_source(375.0, types.SimpleNamespace(device="/dev/null", spi_hz=1_000_000, imu_read_mode=None))
    assert not isinstance(prov, SensorChainProvider) and prov.config.accel_dlpf == 4 and prov.config.read_mode == "poll"


def test_cli_live_dry_run_with_chain(monkeypatch, tmp_path):
    pytest.importorskip("onnxruntime")
    import json
    import signal

    from tiny_aero import cli

    monkeypatch.setenv("TINY_AERO_DRY_RUN", "1")
    monkeypatch.delenv(cli.SENSOR_CHAIN_ENV, raising=False)
    monkeypatch.delenv(cli.IMU_READ_MODE_ENV, raising=False)
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    log = tmp_path / "live.jsonl"
    try:
        rc = cli.main(["live", "--backend", "cpu", "--seconds", "2", "--quiet", "--sensor-chain", "ardupilot-375",
                       "--log", str(log)])
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    assert rc == 0
    recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    assert recs[0]["kind"] == "identity" and recs[0]["source"].endswith("+chain-ardupilot-375")
    wins = [r for r in recs if r["kind"] == "window"]
    summ = [r for r in recs if r["kind"] == "summary"][0]
    # real-time run on a shared host: FIFO resets / invalid windows depend on host load (the deterministic
    # simulator tests above cover them); here only the end-to-end plumbing is checked
    assert wins and all(w["source"].endswith("+chain-ardupilot-375") for w in wins)
    assert summ["error"] is None and "fifo_resets" in summ["sensor_stats"]


def test_fifo_full_before_the_first_read_is_flushed_once_not_counted_as_a_reset():
    """open() enables the FIFO; at 1125 Hz it is full after 37 ms. A late FIRST read loses nothing from the
    stream: one flush, labelled, not a FIFO reset. Later overflows are still counted."""
    clock = SimClock()
    sim = SimIcm20948(clock, seed=3, phase=0.37)
    inner = Icm20948Provider(CHAIN_SPECS["ardupilot-1125"].chip_config(), transport=sim, clock=clock,
                             sleep=clock.sleep, settle_sleep=clock.sleep)
    with inner:
        clock.t += 0.2  # e.g. slow start-up work between open() and the reader thread
        first = inner.read()
        rest = [inner.read() for _ in range(2000)]
        assert inner.stats.fifo_resets == 0 and inner.startup_flushes == 1 and inner.stats.dropped == 0
        assert first.meta.get("fifo_startup_flush") is True and "fifo_reset" not in first.meta
        assert not any("fifo_startup_flush" in s.meta for s in rest)
        clock.t += 0.2  # a stall after the stream started is a real loss
        [inner.read() for _ in range(500)]
        assert inner.stats.fifo_resets == 1 and inner.startup_flushes == 1 and inner.stats.dropped > 0


# ------------------------------------------------------------------------------------------- board check helpers
def _bcc():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts" / "board_chain_check.py"
    spec = importlib.util.spec_from_file_location("board_chain_check", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_analytic_rise_times_match_second_order_butterworth():
    bcc = _bcc()
    # 2nd-order Butterworth: 10-90 % rise ~ 2.15 / (2 pi fc) -> 20 Hz: 17.1 ms, 46 Hz: 7.4 ms, 23.9 Hz: 14.3 ms
    a = bcc.analytic_rise("ardupilot-1125")
    assert a["accel"]["rise_10_90_ms"] == pytest.approx(2.15 / (2 * math.pi * 20) * 1000, rel=0.08)
    assert a["gyro"]["rise_10_90_ms"] == pytest.approx(2.15 / (2 * math.pi * 46) * 1000, rel=0.15)
    d = bcc.analytic_rise("dlpf")
    assert d["accel"]["rise_10_90_ms"] == pytest.approx(2.15 / (2 * math.pi * 23.9) * 1000, rel=0.15)


def test_edge_analysis_recovers_a_known_filter_rise_time():
    bcc = _bcc()
    fs = 375.0
    ba = butter2_lowpass(20.0, fs)
    n = int(4 * fs)
    lab = [int((i // int(0.25 * fs)) % 2) for i in range(n)]  # 2 Hz square, edges every 0.25 s
    x = [0.5 * v for v in lab]
    y = bcc._filt(ba, x)
    samples = [(i / fs, [y[i]] * 6, lab[i]) for i in range(n)]
    rows = bcc.analyse_edges(samples)
    assert len(rows) >= 12
    got = bcc.summarise_edges(rows)["ax"]["rise_10_90_ms_median"]
    want, _ = bcc._rise([0.0] + bcc._filt(ba, [1.0] * 200), 1 / fs, -1 / fs)
    assert got == pytest.approx(1000 * want, abs=0.5)


def _write_session(d, chain, *, invalid=0, resets=0, rate_samples=375 * 600, idle=1.0, anomaly=0, cpu=40.0,
                   source="icm20948-spi+chain-x", elapsed=600.2, startup_flushes=0):
    import json

    (d / f"rest_{chain}_ozet.json").write_text(json.dumps({
        "kaynak": source, "pencere": 7000, "bosta_orani": idle, "olculen_hiz_hz": rate_samples / 600.0,
        "olay_durumlari": {"NORMAL": 1, **({"ANOMALY": anomaly} if anomaly else {})}}))
    (d / f"rest_{chain}.jsonl").write_text(json.dumps({"kind": "summary", "invalid_windows": invalid,
                                                       "elapsed_s": elapsed, "error": None,
                                                       "sensor_stats": {"fifo_resets": resets, "read_errors": 0,
                                                                        "dropped": 0,
                                                                        "startup_flushes": startup_flushes,
                                                                        "chain_resets_gap": 2,
                                                                        "chain_reanchor_continued": 5}}) + "\n")
    (d / f"cpu_{chain}.json").write_text(json.dumps({"cpu_percent_of_one_core": cpu, "wall_s": elapsed + 8}))


def _write_selftest(d, chain, rc=0, **over):
    import json

    seg = {"required": True, "device_anomaly_latency_s": 0.3, "episode_end_after_off_s": 0.4}
    seg.update(over.pop("segment", {}))
    st = {"segments": [seg], "device_false_episodes_at_rest": 0, "backend": "tidl", "error": None,
          "sensor_problems": []}
    st.update(over)
    (d / f"selftest_{chain}_ozet.json").write_text(json.dumps(st))
    if rc is not None:
        (d / f"selftest_{chain}_rc.txt").write_text(f"{rc}\n")


def test_verdict_applies_the_preregistered_board_rule(tmp_path):
    import json

    bcc = _bcc()
    _write_session(tmp_path, "dlpf", cpu=40.0)
    _write_session(tmp_path, "ardupilot-1125", cpu=49.0, startup_flushes=1)
    _write_selftest(tmp_path, "ardupilot-1125")
    v, cand, ref = bcc.judge(tmp_path, "ardupilot-1125")
    assert v["pass"] and v["is_board_measurement"] and all(v["checks"].values()) and not v["quick"]
    # not part of the rule, but reported
    assert cand["startup_flushes"] == 1 and cand["chain_resets"] == {"gap": 2} and cand["chain_reanchor_continued"] == 5
    assert "608.2" in v["cpu_method"] and v["selftest_rehearsal_summary_exit"] == 0
    for kw, key in (({"invalid": 1}, "invalid_windows_0"), ({"resets": 1}, "fifo_resets_0_read_errors_0"),
                    ({"rate_samples": 370 * 600}, "rate_375_pm_1pct"), ({"idle": 0.98}, "idle_share_ge_0_99"),
                    ({"anomaly": 1}, "anomaly_events_0"), ({"cpu": 50.5}, "cpu_le_dlpf_plus_10"),
                    ({"elapsed": 60.1}, "rest_run_ge_600s"), ({"elapsed": 593.0}, "rest_run_ge_600s")):
        _write_session(tmp_path, "ardupilot-1125", **{"cpu": 49.0, **kw})
        v, _, _ = bcc.judge(tmp_path, "ardupilot-1125")
        assert not v["pass"] and not v["checks"][key], key
    _write_session(tmp_path, "ardupilot-1125", cpu=49.0, elapsed=594.5)  # within 1 % of 600 s
    assert bcc.judge(tmp_path, "ardupilot-1125")[0]["pass"]
    # the self-test condition is rehearsal_summary.py exit 0, all of it (ADR-0023 rule 2)
    _write_session(tmp_path, "ardupilot-1125", cpu=49.0)
    for over in ({"segment": {"episode_end_after_off_s": None}}, {"segment": {"device_anomaly_latency_s": None}},
                 {"segment": {"required": False}}, {"device_false_episodes_at_rest": 1}, {"backend": None},
                 {"error": "SensorError: dead bus"}, {"sensor_problems": ["read_errors=3"]}, {"rc": 3},
                 {"rc": None}):
        _write_selftest(tmp_path, "ardupilot-1125", **over)
        if over == {"rc": None}:
            (tmp_path / "selftest_ardupilot-1125_rc.txt").unlink()
        v, _, _ = bcc.judge(tmp_path, "ardupilot-1125")
        assert not v["pass"] and not v["checks"]["selftest_rehearsal_summary_exit_0"], over
    _write_selftest(tmp_path, "ardupilot-1125")
    # a quick rehearsal never passes, even when every check holds
    v, _, _ = bcc.judge(tmp_path, "ardupilot-1125", quick=True)
    assert all(v["checks"].values()) and not v["pass"] and v["quick"]
    assert bcc.main(["verdict", str(tmp_path), "--quick"]) == 3
    k = json.loads((tmp_path / "karar.json").read_text())
    assert k["verdict"]["quick"] is True and k["verdict"]["pass"] is False
    assert k["candidate_rest"]["startup_flushes"] == 0
    # a dry run is never a board measurement
    _write_session(tmp_path, "ardupilot-1125", cpu=49.0, source="dryrun-sim:icm20948-spi+chain-x")
    v, _, _ = bcc.judge(tmp_path, "ardupilot-1125")
    assert all(v["checks"].values()) and not v["pass"] and not v["is_board_measurement"]
    # missing self-test summary -> fail
    _write_session(tmp_path, "ardupilot-1125", cpu=49.0)
    (tmp_path / "selftest_ardupilot-1125_ozet.json").unlink()
    v, _, _ = bcc.judge(tmp_path, "ardupilot-1125")
    assert not v["pass"] and not v["checks"]["selftest_rehearsal_summary_exit_0"]
    assert bcc.main(["verdict", str(tmp_path)]) == 3 and (tmp_path / "karar.json").exists()


def test_cpu_wrapper_reports_child_cpu(tmp_path):
    import json
    import sys

    bcc = _bcc()
    out = tmp_path / "cpu.json"
    rc = bcc.main(["cpu", "--out", str(out), "--", sys.executable, "-c", "sum(range(200000))"])
    d = json.loads(out.read_text())
    assert rc == 0 and d["exit_code"] == 0 and d["wall_s"] > 0 and d["cpu_percent_of_one_core"] >= 0


def test_board_chain_check_script_usage_and_arguments():
    import subprocess
    from pathlib import Path

    sh = Path(__file__).resolve().parents[1] / "scripts" / "board_chain_check.sh"
    r = subprocess.run(["bash", str(sh), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "ADR-0023" in r.stdout and "--dry-run" in r.stdout
    r = subprocess.run(["bash", str(sh), "--candidate", "dlpf"], capture_output=True, text=True)
    assert r.returncode == 2
    text = sh.read_text()
    assert "REST_CAND=600" in text and "/boot" in text  # pre-registered duration; board rule stated
    assert "REST_REF=600" in text  # CPU reference as long as the candidate
    assert "sensor_chain_prova" in text and "selftest_${c}_rc.txt" in text and "--quick" in text
