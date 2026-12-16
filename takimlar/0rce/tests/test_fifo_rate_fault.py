"""ICM-20948 FIFO: frame-rate plausibility, re-anchor after a resync, start-up overflow classification.

Finding of the O1 2026-12-16 session (benchmarks/o1_2026-12-16/OZET.md, cell ``yuk_cpu_varsayilan``): the FIFO
delivered about twice the nominal frame count and the bounded pull-back let the sample timeline run ~56 s ahead of
the host clock without any error; a FIFO count above 512 bytes before the first sample was counted as a read error.
Register-map simulator only (no hardware); the fix is NOT yet validated on the board. No test here reads the
official test set."""

from __future__ import annotations

import hashlib
import random
import struct

import numpy as np
import pytest

from tiny_aero.contracts import VALID_ALL
from tiny_aero.preprocessing import StreamWindower, validate_window
from tiny_aero.runtime import check_window
from tiny_aero.sensors import Icm20948Config, Icm20948Provider, SensorError
from tiny_aero.sensors import icm20948_spi as icm
from tiny_aero.sensors.chain import CHAIN_SPECS, SensorChainProvider
from tiny_aero.sensors.sim_icm20948 import SimClock, SimIcm20948

P375 = 1.0 / 375.0


class DoublingSim(SimIcm20948):
    """Chip that queues every frame twice while ``doubled`` (2x the configured frame rate, as seen on the board)."""

    doubled = True

    def _fifo_push(self, data: bytes) -> None:
        super()._fifo_push(data)
        if self.doubled and len(data) == icm.FIFO_FRAME_LEN:
            super()._fifo_push(data)


def _provider(odr=375.0, sim_cls=SimIcm20948, sleep=None, **cfg):
    clock = SimClock()
    sim = sim_cls(clock, seed=1, odr_hz=odr)
    # event_log=False explicitly: independent of $TINY_AERO_FIFO_EVENT_LOG (the rate_fault event is logged anyway)
    prov = Icm20948Provider(Icm20948Config(read_mode="fifo", **cfg), transport=sim, clock=clock,
                            sleep=sleep(clock) if sleep else clock.sleep, settle_sleep=clock.sleep, event_log=False)
    return prov, sim, clock


# ------------------------------------------------------------------------- nominal streams: bit-identical
def _digest(odr, n, cfg, jitter=False, stall=None, misalign=False, raw=False):
    """Run the scenario and hash every timestamp / validity / meta (without temp_c) / raw burst."""
    rng = random.Random(0)

    def make_sleep(clock):
        def sl(dt):
            extra = 0.0
            if jitter:
                extra = rng.expovariate(1 / 0.002) + (rng.uniform(0.02, 0.08) if rng.random() < 0.01 else 0.0)
            clock.sleep(dt + extra)
        return sl

    prov, sim, clock = _provider(odr, sleep=make_sleep, **cfg)
    prov.raw_bursts = raw
    h = hashlib.sha256()
    with prov:
        if raw:
            k = 0
            while k < n:
                b = prov.read_raw_burst()
                k += b.n
                h.update(struct.pack("<dqqq", b.t_anchor, b.i_anchor, b.i_first, b.n))
                h.update(repr(sorted((a, v) for a, v in b.meta0.items() if a != "temp_c")).encode())
                h.update(b.data)
                if stall and k >= stall[0] and k - b.n < stall[0]:
                    clock.t += stall[1]
        else:
            for i in range(n):
                s = prov.read()
                h.update(struct.pack("<dB", s.t_mono, s.valid))
                h.update(repr(sorted((a, v) for a, v in (s.meta or {}).items() if a != "temp_c")).encode())
                if stall and i == stall[0]:
                    clock.t += stall[1]
                if misalign and i == 500:
                    clock.t += 4 / 375
                    sim._fifo_advance()
                    del sim.fifo[:5]
    st = prov.stats
    assert st.rate_faults == 0
    return h.hexdigest()[:16], st.dropped, st.fifo_resets, st.timestamp_reanchors


# Golden digests computed with the driver BEFORE this fix (commit 0a1ec07): nominal and near-nominal streams,
# including FIFO resets with the timeline slightly ahead of the clock, must stay bit-identical.
GOLDEN = [
    (dict(odr=375.0, n=375 * 20, cfg={}), ("131ad090ea7ea955", 0, 0, 0)),
    (dict(odr=390.0, n=375 * 20, cfg={}), ("9c78f887adf9f1b2", 0, 0, 401)),
    (dict(odr=375.0, n=375 * 30, cfg={}, jitter=True), ("c8f9603a43e13f4b", 0, 0, 0)),
    (dict(odr=390.0, n=3000, cfg={}, stall=(1600, 0.4)), ("00a22b60d9a6ebfa", 142, 1, 125)),
    (dict(odr=390.0, n=3000, cfg={}, misalign=True), ("124fa8964719e5f1", 8, 1, 125)),
    (dict(odr=375.0, n=375 * 20, cfg=dict(fifo_fast=True)), ("131ad090ea7ea955", 0, 0, 0)),
    (dict(odr=390.0, n=375 * 20, cfg=dict(fifo_fast=True), raw=True, stall=(3000, 0.4)),
     ("2f417ce68d3183d1", 141, 1, 378)),
    (dict(odr=1125.0, n=1125 * 20, cfg=dict(sample_rate_div=0, fifo_drain_samples=12)),
     ("b609dae269785365", 0, 0, 0)),
]


@pytest.mark.parametrize("kw,want", GOLDEN, ids=[f"g{i}" for i in range(len(GOLDEN))])
def test_nominal_streams_are_bit_identical_to_before_the_fix(kw, want):
    assert _digest(**kw) == want


# ------------------------------------------------------------------------- 2x frame rate
def _read_until(prov, clock, seconds):
    got, ahead = [], []
    t0 = clock.t
    while clock.t - t0 < seconds:
        s = prov.read()
        got.append(s)
        ahead.append(s.t_mono - clock.t)
    return got, ahead


def test_persistent_double_rate_is_a_sensor_error_with_bounded_lead(capsys):
    prov, _, clock = _provider(sim_cls=DoublingSim)
    got, ahead = [], []
    with prov:
        t0 = clock.t  # after open() (chip start-up settle)
        with pytest.raises(SensorError, match="rate faults in a row"):
            while True:
                s = prov.read()
                got.append(s)
                ahead.append(s.t_mono - clock.t)
    assert prov.stats.rate_faults == icm.FIFO_RATE_FAULT_LIMIT
    assert prov.stats.fifo_resets == icm.FIFO_RATE_FAULT_LIMIT - 1  # the last fault raises instead of resetting
    # fault times: the lead check first (~0.55 s), then one full 2 s rate window after each reset (in quarantine
    # the backwards steps keep the lead from building again): SensorError at ~4.6 s, not after a 60 s run
    ev = list(prov.fifo_events)
    assert [e["cause"] for e in ev] == ["lead", "rate", "rate"]
    assert [e["t"] - t0 for e in ev] == pytest.approx([0.55, 2.58, 4.61], abs=0.05)
    assert clock.t - t0 == pytest.approx(4.61, abs=0.05)
    assert max(ahead) < icm.FIFO_RATE_FAULT_LEAD_S + 16 * P375  # the board run reached ~56 s
    err = capsys.readouterr().err
    assert err.count('"kind": "rate_fault"') == icm.FIFO_RATE_FAULT_LIMIT  # logged even with the event log off
    assert [e["kind"] for e in ev] == ["rate_fault"] * icm.FIFO_RATE_FAULT_LIMIT
    # the drain context is in the event although the event log is off (what a board re-run needs to diagnose)
    for e in ev:
        assert isinstance(e["fifo_count"], int) and e["fifo_count"] > 0 and isinstance(e["status"], int)
        assert e["since_prev_drain_ms"] is not None and e["since_prev_drain_ms"] > 0


def test_transient_double_rate_is_detected_recovered_and_its_windows_are_invalid():
    prov, sim, clock = _provider(sim_cls=DoublingSim)
    sim.doubled = False
    with prov:
        before, _ = _read_until(prov, clock, 3.0)
        sim.doubled = True
        during, ahead_d = _read_until(prov, clock, 1.0)
        sim.doubled = False
        after, ahead_a = _read_until(prov, clock, 6.0)
    st = prov.stats
    assert st.rate_faults == 1 and st.fifo_resets == 1 and st.read_errors == 0
    assert max(ahead_d + ahead_a) < icm.FIFO_RATE_FAULT_LEAD_S + 16 * P375
    assert abs(ahead_a[-1]) < 10 * P375  # anchored to the clock again
    seq = before + during + after
    fault = [i for i, s in enumerate(seq) if "rate_fault" in s.meta]
    assert fault and fault == list(range(fault[0], fault[0] + len(fault)))  # one burst, every frame flagged
    assert all(seq[i].valid == 0 for i in fault)
    first = next(s for s in seq if s.meta.get("fifo_reset") == "rate_fault")
    assert first.meta["timestamp_backstep"] > 0.4 and first.valid == 0 and first.meta["backstep_overlap"]
    assert st.dropped == sum(int(s.meta.get("fifo_lost", 0)) for s in seq)
    # quarantine: every frame stays invalid until a clean 2 s rate window
    suspect = [s for s in seq if s.meta.get("rate_suspect")]
    assert suspect and all(s.valid == 0 for s in suspect)
    assert max(s.t_mono for s in suspect) - first.t_mono == pytest.approx(icm.FIFO_RATE_WINDOW_S, abs=0.1)
    i_first = next(i for i, s in enumerate(seq) if s is first)
    i_last_suspect = max(i for i, s in enumerate(seq) if s.meta.get("rate_suspect"))
    assert all(s.valid == 0 for s in seq[i_first:i_last_suspect + 1])
    assert all(s.valid == VALID_ALL for s in after[-375 * 3:])  # recovered: valid data again
    assert all(s.valid == VALID_ALL for s in before)
    # sensor-fault gate: every window that contains the 2x data or the re-anchor is invalid, none before it
    win = StreamWindower(window=128, stride=32, max_dt=5 * P375)
    from tiny_aero.preprocessing import ValidatorConfig

    vcfg = ValidatorConfig(sample_rate_hz=375.0)
    t_fault = seq[fault[0]].t_mono
    verdicts = []
    for s in seq:
        w = win.push(s)
        if w is not None:
            verdicts.append((w[0][0], w[0][-1], check_window(win, w[0], w[1], vcfg).ok))
    assert all(ok for t_a, t_b, ok in verdicts if t_b < before[-1].t_mono)
    bad = [ok for t_a, t_b, ok in verdicts if t_a <= t_fault <= t_b]
    assert bad and not any(bad)
    assert any(ok for t_a, t_b, ok in verdicts if t_a > first.t_mono + icm.FIFO_RATE_WINDOW_S + 0.5)


def test_rate_window_detects_an_excess_rate_before_the_lead_limit(monkeypatch):
    monkeypatch.setattr(icm, "FIFO_RATE_FAULT_LEAD_S", 100.0)  # isolate the sliding-window rate check
    prov, _, clock = _provider(odr=1.5 * 375.0)
    with prov:
        t0 = clock.t
        with pytest.raises(SensorError):
            _read_until(prov, clock, 30.0)
    assert prov.stats.rate_faults == icm.FIFO_RATE_FAULT_LIMIT
    ev = prov.fifo_events[0]
    assert ev["cause"] == "rate" and ev["rate_hz"] == pytest.approx(562.5, rel=0.02)
    assert ev["t"] - t0 == pytest.approx(icm.FIFO_RATE_WINDOW_S, abs=0.2)


@pytest.mark.parametrize("odr", [1.20 * 375.0, 0.8 * 375.0])
def test_rate_window_alone_does_not_fault_within_20_percent(odr, monkeypatch):
    # The sliding-window rate check on its own (lead check switched off): +-20 % is not a fault. This is NOT the
    # driver's tolerance: with the lead check on, a chip more than ~6 % fast trips it (next tests).
    monkeypatch.setattr(icm, "FIFO_RATE_FAULT_LEAD_S", 100.0)
    prov, _, clock = _provider(odr=odr)
    with prov:
        _read_until(prov, clock, 10.0)
    assert prov.stats.rate_faults == 0


def _run_for(prov, clock, seconds):
    t0 = clock.t
    err = None
    with prov:
        try:
            _read_until(prov, clock, seconds)
        except SensorError as e:
            err = e
    return clock.t - t0, [e["t"] - t0 for e in prov.fifo_events], err


@pytest.mark.parametrize("chip", [386.0, 394.0])  # +3 % / +5 % at drain 8: the pull-back absorbs it
def test_slightly_fast_chip_is_absorbed_by_the_pull_back(chip):
    prov, _, clock = _provider(odr=chip)
    _, events, err = _run_for(prov, clock, 60.0)
    assert err is None and prov.stats.rate_faults == 0 and events == []


def test_chip_6_7_percent_fast_trips_the_lead_check_eventually():
    # +6.7 % at drain 8: just above what 0.5 period per drain absorbs (6.25 %); the lead needs ~2 min to build
    prov, _, clock = _provider(odr=400.0)
    _, events, err = _run_for(prov, clock, 120.0)
    assert err is None and prov.stats.rate_faults == 1 and prov.fifo_events[0]["cause"] == "lead"
    assert 90.0 < events[0] < 120.0


@pytest.mark.parametrize("chip,first_s,limit_s", [(405.0, (20.0, 35.0), 100.0), (450.0, (2.0, 5.0), 20.0)])
def test_persistent_fast_chip_escalates_through_repeated_lead_faults(chip, first_s, limit_s):
    # +8 % / +20 %: below FIFO_RATE_FAULT_RATIO, so every 2 s rate window after a fault is clean and the "in a row"
    # streak restarts; FIFO_LEAD_FAULT_LIMIT lead faults within FIFO_LEAD_FAULT_HORIZON_S end the run instead of
    # cycling through fault, reset and quarantine forever
    prov, _, clock = _provider(odr=chip)
    elapsed, events, err = _run_for(prov, clock, 300.0)
    assert isinstance(err, SensorError) and "lead faults" in str(err)
    assert prov.stats.rate_faults == icm.FIFO_LEAD_FAULT_LIMIT
    assert all(e["cause"] == "lead" for e in prov.fifo_events)
    assert first_s[0] < events[0] < first_s[1] and elapsed < limit_s


def test_chain_v1_and_v2_agree_through_a_rate_fault():
    def run(impl):
        clock = SimClock()
        sim = DoublingSim(clock, seed=1, odr_hz=None, phase=0.37)
        sim.doubled = False
        spec = CHAIN_SPECS["ardupilot-1125"]
        inner = Icm20948Provider(spec.chip_config(fifo_fast=(impl == "v2"), fifo_drain_samples=8), transport=sim,
                                 clock=clock, sleep=clock.sleep, settle_sleep=clock.sleep)
        prov = SensorChainProvider(inner, spec, impl=impl)
        out = []
        with prov:
            for i in range(375 * 8):
                if i == 375 * 2:
                    sim.doubled = True
                if i == 375 * 4:
                    sim.doubled = False
                out.append(prov.read())
        return inner, out

    ia, oa = run("v1")
    ib, ob = run("v2")
    assert ia.stats.rate_faults == ib.stats.rate_faults == 1
    keys = ("rate_fault", "rate_suspect", "fifo_reset", "backstep_overlap", "timestamp_backstep")
    assert [(s.t_mono, s.valid, *(s.meta.get(k) for k in keys)) for s in oa] == \
        [(s.t_mono, s.valid, *(s.meta.get(k) for k in keys)) for s in ob]
    assert any(s.valid == 0 and s.meta.get("rate_suspect") for s in oa)


def test_rate_faults_reach_sensor_stats_of():
    from tiny_aero.runtime import ThreadedSource, sensor_stats_of

    prov, sim, clock = _provider(sim_cls=DoublingSim)
    sim.doubled = False
    with prov:
        _read_until(prov, clock, 1.0)
        sim.doubled = True
        _read_until(prov, clock, 1.0)
    assert sensor_stats_of(ThreadedSource(prov))["rate_faults"] == 1


# ------------------------------------------------------------------------- resync re-anchor
def _drain_pending(prov):
    out = []
    while prov.buffered_samples():
        out.append(prov.read())
    return out


def test_resync_with_timeline_ahead_steps_back_to_the_clock_and_counts_the_loss():
    prov, sim, clock = _provider()
    lead = 0.1  # far more than FIFO_REANCHOR_PERIODS, below the rate-fault lead limit
    with prov:
        a = [prov.read() for _ in range(300)]
        a += _drain_pending(prov)
        prov._t_anchor += lead  # timeline ahead of the clock (e.g. what a too-fast FIFO leaves behind)
        prov._last_t += lead
        sim._fifo_overflow = True  # the next drain resets the FIFO
        b = [prov.read() for _ in range(300)]
    first = b[0]
    assert first.meta["fifo_reset"] == "overflow"
    assert first.meta["timestamp_backstep"] == pytest.approx(lead, abs=10 * P375)
    # frames lost: the ones discarded by the reset, estimated from the clock (the old max() clamp reported 0)
    assert prov.stats.dropped == first.meta["fifo_lost"] >= 5
    # on the clock again: the real gap since the last delivered frame, not after its (ahead) timestamp
    assert first.t_mono - a[-1].t_mono == pytest.approx((first.meta["fifo_lost"] + 1) * P375, abs=1.5 * P375)
    assert prov.stats.rate_faults == 0
    np.testing.assert_allclose(np.diff([s.t_mono for s in b]), P375, atol=1e-9)


def test_resync_with_small_lead_keeps_monotonic_order():
    prov, sim, clock = _provider()
    with prov:
        a = [prov.read() for _ in range(300)]
        a += _drain_pending(prov)
        prov._t_anchor += 3 * P375  # within FIFO_REANCHOR_PERIODS: the previous clamp behaviour stays
        prov._last_t += 3 * P375
        sim._fifo_overflow = True
        b = [prov.read() for _ in range(100)]
    assert "timestamp_backstep" not in b[0].meta
    assert b[0].t_mono > a[-1].t_mono


# ------------------------------------------------------------------------- start-up overflow
def test_startup_count_above_fifo_size_is_a_startup_flush_not_a_read_error():
    prov, sim, clock = _provider()
    orig = sim._read_block
    state = {"n": 0}

    def big_first(reg, n):
        out = orig(reg, n)
        if reg == icm.REG_FIFO_COUNTH and state["n"] == 0:
            state["n"] += 1
            return bytes([672 >> 8, 672 & 0xFF])  # as on the board: 672 bytes, before the first sample
        return out

    sim._read_block = big_first
    with prov:
        got = [prov.read() for _ in range(50)]
    assert state["n"] == 1
    assert prov.stats.read_errors == 0 and prov.stats.fifo_resets == 0
    assert prov.startup_flushes == 1 and got[0].meta.get("fifo_startup_flush") is True
    assert all(s.valid == VALID_ALL for s in got)


def test_count_above_fifo_size_after_the_first_sample_is_still_a_read_error():
    prov, sim, clock = _provider()
    orig = sim._read_block
    state = {"arm": False}

    def big(reg, n):
        out = orig(reg, n)
        if reg == icm.REG_FIFO_COUNTH and state["arm"]:
            state["arm"] = False
            return bytes([672 >> 8, 672 & 0xFF])
        return out

    sim._read_block = big
    with prov:
        [prov.read() for _ in range(50)]
        _drain_pending(prov)
        state["arm"] = True
        [prov.read() for _ in range(50)]
    assert prov.stats.read_errors == 1 and prov.startup_flushes == 0


def test_nominal_windows_stay_valid():
    prov, _, clock = _provider()
    with prov:
        got, _ = _read_until(prov, clock, 5.0)
    t = np.array([s.t_mono for s in got])
    x = np.array([s.vector() for s in got])
    for i in range(0, len(t) - 128, 32):
        assert validate_window(t[i:i + 128], x[i:i + 128]).ok
    assert prov.stats.rate_faults == 0 and all(s.valid == VALID_ALL for s in got)


# ------------------------------------------------------------------------- downstream: windows over the 2x data
def _windows_by_phase(seq, phase):
    """Feed ``seq`` through StreamWindower + check_window; Counter of (ok, phases in the window)."""
    from collections import Counter

    from tiny_aero.preprocessing import ValidatorConfig

    win = StreamWindower(window=128, stride=32, max_dt=5 * P375)
    vcfg = ValidatorConfig(sample_rate_hz=375.0)
    c: Counter = Counter()
    for s in seq:
        w = win.push(s)
        if w is not None:
            c[(check_window(win, w[0], w[1], vcfg).ok, frozenset(phase[id(b)] for b in win._buf))] += 1
    return c, win


def _double_for(seconds, after=8.0):
    """3 s nominal, ``seconds`` of 2x, ``after`` s nominal; every sample tagged pre / 2x-before (detection) /
    2x-after / post."""
    prov, sim, clock = _provider(sim_cls=DoublingSim)
    sim.doubled = False
    seq, phase = [], {}

    def take(label):
        s = prov.read()
        seq.append(s)
        phase[id(s)] = label

    with prov:
        t0 = clock.t
        while clock.t - t0 < 3.0:
            take("pre")
        sim.doubled = True
        t1 = clock.t
        while clock.t - t1 < seconds:
            take("2x-after" if prov.stats.rate_faults else "2x-before")
        sim.doubled = False
        t2 = clock.t
        while clock.t - t2 < after:
            take("post")
    return prov, seq, phase


@pytest.mark.parametrize("seconds", [0.55, 1.0, 1.5, 3.0])
def test_no_valid_window_contains_2x_data_after_the_detection(seconds):
    # The backwards steps in quarantine make the windower drop the overlapping frames; every frame of a
    # quarantined burst is invalid, so the frames it does accept still make each window over them invalid.
    prov, seq, phase = _double_for(seconds)
    assert prov.stats.rate_faults >= 1
    c, win = _windows_by_phase(seq, phase)
    assert win.dropped > 0  # the backwards steps did happen
    assert sum(n for (ok, ph), n in c.items() if "2x-after" in ph) > 0
    assert not any(ok for (ok, ph), n in c.items() if "2x-after" in ph)
    assert any(ok for (ok, ph), n in c.items() if ph == {"post"})  # recovered afterwards
    # known gap (LIMITATIONS): the ~0.5 s of 2x data before the detection is not invalidated afterwards
    assert any(ok for (ok, ph), n in c.items() if "2x-before" in ph)


def test_short_double_rate_transient_is_not_detected():
    # known gap (LIMITATIONS): 0.3 s of 2x never builds the 0.5 s lead and never fills a 2 s rate window
    prov, seq, phase = _double_for(0.3)
    assert prov.stats.rate_faults == 0
    c, _ = _windows_by_phase(seq, phase)
    assert any(ok for (ok, ph), n in c.items() if "2x-before" in ph)


def test_reset_backstep_on_a_near_nominal_chip_invalidates_the_seam():
    # chip 400 Hz (+6.7 %, below the lead limit for minutes): the timeline sits ~8+ periods ahead, so an ordinary
    # overflow reset steps back. The windower drops the overlapping frames; the flagged seam keeps it from
    # stitching the two time bases into a valid window.
    prov, sim, clock = _provider(odr=400.0)
    seq, phase = [], {}
    with prov:
        t0 = clock.t
        while clock.t - t0 < 10.0:
            s = prov.read()
            seq.append(s)
            phase[id(s)] = "a"
        for s in _drain_pending(prov):
            seq.append(s)
            phase[id(s)] = "a"
        sim._fifo_overflow = True
        while clock.t - t0 < 20.0:
            s = prov.read()
            seq.append(s)
            phase[id(s)] = "b"
    first = next(s for s in seq if s.meta.get("fifo_reset"))
    assert first.meta["timestamp_backstep"] > 8 * P375 and first.meta["backstep_overlap"] and first.valid == 0
    assert prov.stats.rate_faults == 0
    c, win = _windows_by_phase(seq, phase)
    assert win.dropped > 0
    across = [ok for (ok, ph), n in c.items() if ph == {"a", "b"}]
    assert across and not any(across)
    assert any(ok for (ok, ph), n in c.items() if ph == {"b"})


def test_quarantine_ends_with_frequent_resets_after_the_fault():
    # after a rate fault, overflow resets every 0.7 s (heavily loaded host): the rate window continues across the
    # resets, so a clean 2 s window still ends the quarantine about FIFO_RATE_WINDOW_S after the fault
    prov, sim, clock = _provider(sim_cls=DoublingSim)
    sim.doubled = False
    seq = []
    with prov:
        t0 = clock.t
        while clock.t - t0 < 3.0:
            seq.append((clock.t - t0, prov.read()))
        sim.doubled = True
        while clock.t - t0 < 4.0:
            seq.append((clock.t - t0, prov.read()))
        sim.doubled = False
        nxt = 4.7
        while clock.t - t0 < 14.0:
            if clock.t - t0 >= nxt:
                sim._fifo_overflow = True
                nxt += 0.7
            seq.append((clock.t - t0, prov.read()))
    assert prov.stats.rate_faults == 1 and prov.stats.fifo_resets > 10
    last_suspect = max(t for t, s in seq if s.meta.get("rate_suspect"))
    assert last_suspect < 4.0 + icm.FIFO_RATE_WINDOW_S + 0.5
    assert all(s.valid == VALID_ALL for t, s in seq if t > 8.0 and not s.meta.get("fifo_reset"))


# ------------------------------------------------------------------------- 2x with frequent FIFO resets
def _stalling_sleep(seed, every=0.2, stall=(0.06, 0.15)):
    """Loaded host: sleep overshoot plus a 60-150 ms stall about every ``every`` s (at 2x the 512-byte FIFO
    overflows after ~56 ms, so nearly every stall is an overflow reset)."""
    rng = random.Random(seed)

    def make(clock):
        nxt = [clock.t + every]

        def sl(dt):
            extra = rng.expovariate(500.0)
            if clock.t >= nxt[0]:
                extra += rng.uniform(*stall)
                nxt[0] = clock.t + rng.expovariate(1.0 / every)
            clock.t += max(0.0, dt) + extra
        return sl
    return make


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_persistent_double_rate_with_frequent_overflow_resets_is_detected_and_escalates(seed):
    # Review finding: when every FIFO reset emptied the rate window and the reset backstep removed the lead, a
    # persistent 2x with an overflow reset every ~0.2 s ran for minutes with one fault and no SensorError. The rate
    # windows now continue across resets (and the short window catches a 2x before the first detection).
    clock = SimClock()
    sim = DoublingSim(clock, seed=1, odr_hz=375.6)
    prov = Icm20948Provider(Icm20948Config(read_mode="fifo"), transport=sim, clock=clock,
                            sleep=_stalling_sleep(seed)(clock), settle_sleep=clock.sleep, event_log=False)
    win = StreamWindower(window=128, stride=32, max_dt=5 * P375)
    valid_before = valid_after = 0
    with prov:
        t0 = clock.t
        with pytest.raises(SensorError, match="rate faults in a row"):
            while clock.t - t0 < 60.0:
                s = prov.read()
                w = win.push(s)
                if w is not None and win.last_valid_min == VALID_ALL:
                    if prov.stats.rate_faults:
                        valid_after += 1
                    else:
                        valid_before += 1
    ev = [e for e in prov.fifo_events if e["kind"] == "rate_fault"]
    assert len(ev) == icm.FIFO_RATE_FAULT_LIMIT and prov.stats.fifo_resets > 20  # the resets did come often
    assert ev[0]["t"] - t0 < 2.5  # detected within a few seconds (before: one fault in 60 s)
    assert clock.t - t0 < 20.0  # escalated (before: no SensorError in 60 s)
    assert valid_after == 0  # no valid window after the first detection
    assert valid_before <= 20  # known gap: the 2x data before the detection is not invalidated afterwards


@pytest.mark.parametrize("chip", [375.0, 393.75])
def test_nominal_chip_with_frequent_overflow_resets_has_no_rate_fault(chip):
    # the same host load at the nominal frame rate (and +5 %): many overflow resets, no rate fault
    clock = SimClock()
    sim = SimIcm20948(clock, seed=1, odr_hz=chip)
    prov = Icm20948Provider(Icm20948Config(read_mode="fifo"), transport=sim, clock=clock,
                            sleep=_stalling_sleep(5, every=0.2, stall=(0.06, 0.2))(clock), settle_sleep=clock.sleep,
                            event_log=False)
    with prov:
        got, _ = _read_until(prov, clock, 60.0)
    assert prov.stats.fifo_resets > 50 and prov.stats.rate_faults == 0
    assert not any(s.meta.get("rate_suspect") or s.meta.get("rate_fault") for s in got)


def test_failed_fifo_reset_after_a_rate_fault_keeps_the_reason_and_counts_once():
    prov, _, clock = _provider(sim_cls=DoublingSim)
    orig = prov.reset_fifo
    calls = {"n": 0}

    def failing_after_fault():
        if prov.stats.rate_faults and calls["n"] == 0:
            calls["n"] += 1
            raise OSError("SPI write failed")
        orig()

    with prov:
        prov.reset_fifo = failing_after_fault
        got, _ = _read_until(prov, clock, 1.0)
    st = prov.stats
    assert calls["n"] == 1 and st.rate_faults == 1
    assert st.fifo_resets == 1 and st.read_errors == 1  # one reset attempt, no second "read_error" resync
    first = next(s for s in got if s.meta.get("fifo_reset"))
    assert first.meta["fifo_reset"] == "rate_fault" and first.valid == 0
