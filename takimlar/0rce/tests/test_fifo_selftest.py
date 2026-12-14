"""ICM-20948 self-test stimulus (ADR-0013) in the hardware FIFO read mode: register sequence, label/timestamp
alignment and window validity. Simulator only (sim_icm20948.py); NOT a board measurement."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from tiny_aero.preprocessing import validate_window
from tiny_aero.sensors import icm20948_spi as icm
from tiny_aero.sensors.icm20948_spi import Icm20948Config, Icm20948Provider
from tiny_aero.sensors.sim_icm20948 import SimClock, SimIcm20948
from tiny_aero.stimulus import StimulusControl

RATE = 375.0
STRICT = {"timestamp_gap", "excessive_jitter", "out_of_order_or_duplicate"}


class LoggingSim(SimIcm20948):
    """Simulator that logs every SPI transfer as (op, bank, reg, nbytes) for register-sequence checks."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.xlog = []

    def xfer(self, tx):
        reg = tx[0] & 0x7F
        op = "r" if tx[0] & 0x80 else "w"
        self.xlog.append((op, self.bank, reg, len(tx) - 1))
        return super().xfer(tx)


def _setup(cmd="off", sleep_jitter=None, odr=RATE, sim_cls=SimIcm20948, phase=0.5, poll_s=0.1, seed=1, **cfg):
    clock = SimClock()
    sim = sim_cls(clock, seed=seed, odr_hz=odr, phase=phase, st_accel_mg=200.0, st_gyro_dps=40.0,
                  record_frames=True)
    box = {"text": cmd}
    ctl = StimulusControl("/x", poll_s=poll_s, reader=lambda _p: box["text"])
    sleep = clock.sleep if sleep_jitter is None else (lambda dt: clock.sleep(dt + sleep_jitter()))
    prov = Icm20948Provider(Icm20948Config(read_mode="fifo", **cfg), transport=sim, clock=clock, sleep=sleep,
                            settle_sleep=clock.sleep, stimulus=ctl)
    return prov, sim, box, clock


def _run(prov, box, schedule, n):
    """Read ``n`` samples; ``schedule`` = {sample index: control-file text} (the operator's commands)."""
    out = []
    for i in range(n):
        if i in schedule:
            box["text"] = schedule[i]
        s = prov.read()
        assert s is not None
        out.append(s)
    return out


def _truth(sim, n):
    """Ground truth per frame from the simulator: were the accel self-test bits set at the frame's sample tick."""
    assert len(sim.frame_log) >= n
    return [bool(a) for _, a, _g in sim.frame_log[:n]]


def _window_issues(samples, window=512, stride=32):
    t = np.array([s.t_mono for s in samples])
    x = np.array([s.vector() for s in samples])
    return [set(validate_window(t[i:i + window], x[i:i + window]).issues)
            for i in range(0, len(t) - window + 1, stride)]


# ------------------------------------------------------------------------------------- register sequence
def test_selftest_bits_switch_between_drains_never_inside_one():
    prov, sim, box, _ = _setup(sim_cls=LoggingSim)
    with prov:
        _run(prov, box, {200: "square 8", 1200: "off"}, 1500)
    log = sim.xlog
    st_writes = [i for i, (op, b, r, _n) in enumerate(log)
                 if op == "w" and b == 2 and r in (icm.REG_B2_ACCEL_CONFIG_2, icm.REG_B2_GYRO_CONFIG_2)]
    assert len(st_writes) >= 2 * 14  # ~4 s of an 8 Hz square wave: both registers, every edge
    # A drain is INT_STATUS_2 -> FIFO_COUNT -> FIFO_R_W burst(s) -> TEMP_OUT, all in bank 0. Nothing (no bank
    # switch, no self-test write) may fall between the FIFO_COUNT read and the data reads that use that count.
    n_bursts = 0
    for prev, cur in zip(log, log[1:]):
        if cur[0] == "r" and cur[2] == icm.REG_FIFO_R_W:
            n_bursts += 1
            assert cur[1] == 0 and prev[0] == "r" and prev[1] == 0 \
                and prev[2] in (icm.REG_FIFO_COUNTH, icm.REG_FIFO_R_W), (prev, cur)
        if cur[0] == "r" and cur[2] == icm.REG_TEMP_OUT_H:
            assert prev[0] == "r" and prev[2] == icm.REG_FIFO_R_W, (prev, cur)
    assert n_bursts > 100
    # every ST switch is a complete read-modify-write of both registers that ends back in bank 0
    for i in st_writes:
        nxt = [x for x in log[i + 1:i + 6] if x[0] == "w" and x[2] == icm.REG_BANK_SEL]
        assert nxt, "set_self_test must return to bank 0"
    assert sim.bank == 0
    # bits cleared at the end, FIFO never reset by the stimulus
    assert sim.regs[2][icm.REG_B2_ACCEL_CONFIG_2] & icm.ACCEL_ST_BITS == 0
    assert prov.stats.fifo_resets == 0 and prov.stats.dropped == 0


def test_fifo_reset_is_not_used_to_switch_the_stimulus():
    prov, sim, box, _ = _setup(sim_cls=LoggingSim)
    with prov:
        n_init = sum(1 for op, b, r, _n in sim.xlog if op == "w" and r == icm.REG_FIFO_RST)
        _run(prov, box, {100: "square 10"}, 1500)
    n_all = sum(1 for op, b, r, _n in sim.xlog if op == "w" and r == icm.REG_FIFO_RST)
    assert n_all == n_init  # no FIFO reset after start-up: the FIFO keeps its frames across ST switches
    assert sim.self_test_toggles >= 2 * 2 * 15


def test_close_clears_the_bits_in_fifo_mode():
    prov, sim, box, _ = _setup()
    with prov:
        _run(prov, box, {10: "on"}, 200)
        assert sim.regs[2][icm.REG_B2_ACCEL_CONFIG_2] & icm.ACCEL_ST_BITS
        assert sim.regs[2][icm.REG_B2_GYRO_CONFIG_2] & icm.GYRO_ST_BITS
    assert sim.regs[2][icm.REG_B2_ACCEL_CONFIG_2] & icm.ACCEL_ST_BITS == 0
    assert sim.regs[2][icm.REG_B2_GYRO_CONFIG_2] & icm.GYRO_ST_BITS == 0


def test_axes_selection_in_fifo_mode():
    clock = SimClock()
    sim = SimIcm20948(clock, seed=1, odr_hz=RATE)
    box = {"text": "on"}
    ctl = StimulusControl("/x", poll_s=0.0, reader=lambda _p: box["text"])
    prov = Icm20948Provider(Icm20948Config(read_mode="fifo"), transport=sim, clock=clock, sleep=clock.sleep,
                            settle_sleep=clock.sleep, stimulus=ctl, selftest_axes="gyro")
    with prov:
        for _ in range(100):
            prov.read()
        assert sim.regs[2][icm.REG_B2_GYRO_CONFIG_2] & icm.GYRO_ST_BITS == icm.GYRO_ST_BITS
        assert sim.regs[2].get(icm.REG_B2_ACCEL_CONFIG_2, 0) & icm.ACCEL_ST_BITS == 0


# ------------------------------------------------------------------------------------- timing alignment
@pytest.mark.parametrize("odr,phase", [(375.0, 0.5), (375.0, 0.05), (375.0, 0.95), (371.0, 0.3), (379.0, 0.7)])
def test_labels_follow_the_bits_at_each_frames_own_tick(odr, phase):
    """Each sample's ``stimulus`` label must match the self-test bits in force when the chip wrote that frame,
    except for at most one frame next to each switch (timestamps are reconstructed, see _drain_fifo)."""
    prov, sim, box, _ = _setup(odr=odr, phase=phase)
    n = int(RATE * 8)
    with prov:
        got = _run(prov, box, {300: "square 8", 1500: "off", 1900: "square 3", 2700: "off"}, n)
    assert prov.stats.dropped == 0 and prov.stats.fifo_resets == 0
    truth = _truth(sim, n)
    label = [bool(s.meta["stimulus"]) for s in got]
    edges = [i for i in range(1, n) if truth[i] != truth[i - 1]]
    assert len(edges) >= 2 * 8 + 2 * 2  # the square waves really toggled the chip
    bad = [i for i in range(n) if truth[i] != label[i]]
    for i in bad:  # only frames adjacent to a real switch may disagree
        assert any(abs(i - e) <= 1 for e in edges), (i, edges[:5])
    assert len(bad) <= len(edges)
    # the command label changes on the sample stream exactly once per command
    modes = [s.meta["stimulus_mode"] for s in got]
    changes = [modes[0]] + [m for a, m in zip(modes, modes[1:]) if m != a]
    assert changes == ["off", "square:8Hz", "off", "square:3Hz", "off"]


def test_square_edges_are_on_schedule_not_on_drain_slots():
    """A 20 Hz square wave (25 ms half period) is close to the 21.3 ms drain cadence: the switch must follow the
    stimulus schedule (one extra wake-up per edge), not be quantised to drain slots."""
    prov, sim, box, clock = _setup(poll_s=0.0)
    with prov:
        _run(prov, box, {100: "square 20"}, int(RATE * 3))
        since = prov.stimulus.since
    truth = _truth(sim, int(RATE * 3))
    times = [t for t, _a, _g in sim.frame_log[:len(truth)]]
    on_starts = [times[i] for i in range(1, len(truth)) if truth[i] and not truth[i - 1]]
    assert len(on_starts) >= 40
    half = 0.025
    for t in on_starts[1:]:
        k = (t - since) / half
        # the frame tick right after a scheduled edge: within one sample period of it
        assert abs(k - round(k)) * half <= 1.0 / RATE + 1e-9 and round(k) % 2 == 0


def test_short_pulse_is_not_lost_between_drains():
    """pulse 5 ms is shorter than a drain period (21.3 ms): the edge wake-up still applies and removes it."""
    prov, sim, box, _ = _setup(poll_s=0.0)
    n = int(RATE * 1.5)
    with prov:
        got = _run(prov, box, {200: "pulse 5"}, n)
    truth = _truth(sim, n)
    on = sum(truth)
    assert 1 <= on <= 3  # 5 ms at 375 Hz = 1.9 frames
    labels = sum(s.meta["stimulus"] for s in got)
    assert abs(labels - on) <= 1
    assert sim.regs[2][icm.REG_B2_ACCEL_CONFIG_2] & icm.ACCEL_ST_BITS == 0  # off again while running


def test_auto_off_edge_is_honoured_without_spinning():
    prov, sim, box, clock = _setup(poll_s=0.0)
    prov.stimulus.max_on_s = 0.5
    with prov:
        t0 = clock()
        _run(prov, box, {50: "on"}, int(RATE * 2))
        assert clock() - t0 < 2.5  # the provider paced itself; no busy loop on a stale edge
    assert prov.stimulus.spec.mode == "off"
    assert sim.regs[2][icm.REG_B2_ACCEL_CONFIG_2] & icm.ACCEL_ST_BITS == 0


def test_failed_selftest_write_is_counted_retried_and_labelled_conservatively():
    prov, sim, box, _ = _setup(poll_s=0.0)
    real = sim._write
    fail = {"n": 1}

    def flaky(reg, val):
        if sim.bank == 2 and reg == icm.REG_B2_ACCEL_CONFIG_2 and val & icm.ACCEL_ST_BITS and fail["n"] > 0:
            fail["n"] -= 1
            raise OSError(5, "simulated EIO")
        real(reg, val)

    with prov:
        sim._write = flaky
        got = _run(prov, box, {100: "on"}, 400)
    assert prov.stats.read_errors == 1
    assert sim.regs[2].get(icm.REG_B2_ACCEL_CONFIG_2, 0) & icm.ACCEL_ST_BITS == 0  # cleared on close
    truth = _truth(sim, 400)
    label = [bool(s.meta["stimulus"]) for s in got]
    # never labelled OFF while the chip had any self-test bit on
    gyro = [bool(g) for _t, _a, g in sim.frame_log[:400]]
    unlabelled_on = sum(1 for a, g, lab in zip(truth, gyro, label) if (a or g) and not lab)
    assert unlabelled_on <= 1  # at most the one frame next to the switch (timestamp reconstruction)
    assert sum(truth) > 200  # the retry switched the accel bits on


# ------------------------------------------------------------------------------------- validity
def test_demo_timeline_under_host_jitter_gives_no_invalid_windows():
    """The demo's auto timeline (10 off, 10 square 8, 10 off, 8 square 3, 12 off) in FIFO mode with simulated host
    jitter (every wait overshoots, mean 2 ms; 1 % of waits stall 20-80 ms): no timestamp_gap / jitter / order
    finding in any window, nothing dropped. A model, not a board measurement."""
    rng = random.Random(0)

    def jitter():
        return rng.expovariate(1 / 0.002) + (rng.uniform(0.02, 0.08) if rng.random() < 0.01 else 0.0)

    prov, sim, box, _ = _setup(sleep_jitter=jitter)
    n = int(RATE * 50)
    s = int(RATE)
    with prov:
        got = _run(prov, box, {0: "off", 10 * s: "square 8", 20 * s: "off", 30 * s: "square 3", 38 * s: "off"}, n)
    assert prov.stats.dropped == 0 and prov.stats.fifo_resets == 0 and prov.stats.read_errors == 0
    issues = _window_issues(got)
    assert len(issues) > 500
    assert not any(STRICT & i for i in issues)
    assert sim.self_test_toggles > 2 * (2 * 8 * 10 + 2 * 3 * 8) * 0.9
    t = np.array([x.t_mono for x in got])
    assert np.all(np.diff(t) > 0)


def test_validator_still_flags_a_real_gap_with_the_stimulus_on():
    """The strict check is not weakened: a host stall longer than the FIFO depth during a self-test run still
    shows up as an overflow reset, dropped samples and a timestamp_gap window."""
    stall = {"armed": False}

    def jitter():
        if stall["armed"]:
            stall["armed"] = False
            return 0.3  # 300 ms > 112 ms FIFO depth
        return 0.0

    prov, sim, box, _ = _setup(sleep_jitter=jitter)
    with prov:
        got = _run(prov, box, {100: "square 8"}, 2000)
        stall["armed"] = True
        got += _run(prov, box, {}, 2000)
    assert prov.stats.fifo_resets >= 1 and prov.stats.dropped > 0
    assert any("timestamp_gap" in i for i in _window_issues(got))


def test_wait_overshoot_without_stimulus_is_not_counted_late():
    """Without a stimulus the FIFO pacing is the one soaked on the board: a wait that overshoots its drain slot by
    more than one drain period (30 ms > 21.3 ms) catches up without adding to ``stats.late``, as before."""
    clock = SimClock()
    sim = SimIcm20948(clock, seed=1, odr_hz=RATE, phase=0.5)
    stall = {"armed": False}

    def sleep(dt):
        clock.sleep(dt + (0.03 if stall["armed"] else 0.0))
        stall["armed"] = False

    prov = Icm20948Provider(Icm20948Config(read_mode="fifo"), transport=sim, clock=clock, sleep=sleep,
                            settle_sleep=clock.sleep)
    with prov:
        for _ in range(500):
            assert prov.read() is not None
        stall["armed"] = True
        for _ in range(500):
            assert prov.read() is not None
    assert not stall["armed"]  # the overshoot was applied
    assert prov.stats.late == 0 and prov.stats.dropped == 0 and prov.stats.fifo_resets == 0


def test_run_stream_stimulus_records_carry_sample_timestamps(tmp_path):
    pytest.importorskip("onnxruntime")
    from tiny_aero.events import JsonlLogger
    from tiny_aero.inference import OnnxModel, default_model_dir
    from tiny_aero.runtime import run_stream

    model = OnnxModel(default_model_dir(), backend="cpu")
    prov, sim, box, _ = _setup(poll_s=0.0)
    seen = []

    class Tap:
        def __init__(self, p):
            self.p = p

        def __iter__(self):
            for i, s in enumerate(self.p):
                if i == 600:
                    box["text"] = "square 8"
                if i == 2000:
                    box["text"] = "off"
                seen.append(s)
                yield s

    p = tmp_path / "log.jsonl"
    with open(p, "w") as fh, prov:
        stats = run_stream(Tap(prov), model, JsonlLogger(fh), max_windows=80, measure_e2e=False,
                           spectrum_every_s=0)
    recs = [json.loads(line) for line in open(p)]
    st = [r for r in recs if r["kind"] == "stimulus"]
    assert [r["mode"] for r in st] == ["off", "square:8Hz", "off"]
    stamps = {s.t_mono for s in seen}
    assert all(r["t_mono"] in stamps for r in st)  # each record is the timestamp of a real sample
    assert stats.invalid_windows == 0
