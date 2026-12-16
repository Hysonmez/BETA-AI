"""ADR-0027 sensor chain v2: the fused raw-burst path and the fast 2-ioctl FIFO drain give the SAME output as the
ADR-0023 chain (v1: per-frame SensorSample + ChainFilter.push) on the register-map simulator, including flags,
meta, sequence numbers and counters; the dlpf paths are unchanged. Simulator and synthetic data only; NOT a board
measurement. No test here reads the official test set."""

from __future__ import annotations

import ctypes
import json
import random
import types

import pytest

from tiny_aero.contracts import VALID_ACCEL, VALID_ALL, VALID_GYRO
from tiny_aero.sensors import icm20948_spi as icm
from tiny_aero.sensors.chain import CHAIN_SPECS, ChainFilter, SensorChainProvider
from tiny_aero.sensors.icm20948_spi import Icm20948Config, Icm20948Provider, SpidevTransport, SpiIocTransfer
from tiny_aero.sensors.sim_icm20948 import SimClock, SimIcm20948

V2_KEYS = {"chain_impl_v2", "spi_hz", "fifo_drain_samples", "fifo_fast"}


class FaultSim(SimIcm20948):
    """Simulator whose chip frames number ``sat`` saturate (accel x / gyro z) and ``dead`` read as dead bus."""

    def __init__(self, *a, sat=(), dead=(), ones=(), **kw):
        self._m = 0
        self._sat, self._dead, self._ones = set(sat), set(dead), set(ones)
        super().__init__(*a, **kw)

    def _sample(self, t=None):
        blk = super()._sample(t)
        m, self._m = self._m, self._m + 1
        if m in self._sat:
            vals = list(icm._RAW_STRUCT.unpack(blk))
            vals[0] = 32767 if m % 2 else -32768
            if m % 3 == 0:
                vals[5] = 32767
            blk = icm._RAW_STRUCT.pack(*vals)
        if m in self._dead:
            blk = b"\x00" * 14
        if m in self._ones:
            blk = b"\xff" * 14
        return blk


class CountingSim(SimIcm20948):
    """Counts transport calls: ``ioctls`` (one per xfer or per xfer_multi) and ``transfers``."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.ioctls = self.transfers = 0
        self._in_multi = False

    def xfer(self, tx):
        if not self._in_multi:
            self.ioctls += 1
        self.transfers += 1
        return super().xfer(tx)

    def xfer_multi(self, txs):
        self.ioctls += 1
        self._in_multi = True
        try:
            return [self.xfer(t) for t in txs]
        finally:
            self._in_multi = False


def _run(impl, n_out, name="ardupilot-1125", seed=1, odr_hz=None, jitter=None, stall_at=None, fault_hook=None,
         stimulus=None, schedule=None, sim_cls=SimIcm20948, sim_kw=None, event_log=False, drain=8):
    clock = SimClock()
    sim = sim_cls(clock, seed=seed, odr_hz=odr_hz, phase=0.37, st_accel_mg=400.0, st_gyro_dps=100.0,
                  **(sim_kw or {}))
    calls = {"n": 0}

    def sleep(dt):
        calls["n"] += 1
        if fault_hook is not None:
            fault_hook(calls["n"], sim)
        extra = 0.0
        if jitter is not None:
            extra += jitter()
        if stall_at is not None and calls["n"] in stall_at:
            extra += 0.080
        clock.sleep(dt + extra)

    spec = CHAIN_SPECS[name]
    cfg = spec.chip_config(fifo_fast=(impl == "v2"), fifo_drain_samples=drain)
    inner = Icm20948Provider(cfg, transport=sim, clock=clock, sleep=sleep, settle_sleep=clock.sleep,
                             stimulus=stimulus, event_log=event_log)
    prov = SensorChainProvider(inner, spec, impl=impl)
    out = []
    with prov:
        for i in range(n_out):
            if schedule is not None:
                schedule(i)
            s = prov.read()
            if s is None:
                break
            out.append(s)
        stats = prov.sensor_stats.as_dict()
    return prov, inner, sim, out, stats


def _assert_same(a, b):
    """v1 run a == v2 run b: every output sample field, the wrapper and driver counters."""
    pa, ia, _, oa, sa = a
    pb, ib, _, ob, sb = b
    assert len(oa) == len(ob) and len(oa) > 0
    worst = 0.0
    for x, y in zip(oa, ob):
        assert (x.t_mono, x.source, x.seq, x.valid) == (y.t_mono, y.source, y.seq, y.valid)
        assert x.meta == y.meta
        for u, v in zip(x.vector(), y.vector()):
            worst = max(worst, abs(u - v))
        assert x.vector() == y.vector()  # bit-identical (ADR-0027 E1 asks for <= 1e-12)
    assert worst <= 1e-12
    assert {k: v for k, v in sb.items() if k not in V2_KEYS} == sa
    assert sb["chain_impl_v2"] == 1 and sb["fifo_fast"] == 1 and "chain_impl_v2" not in sa
    assert pa.stats.as_dict() == pb.stats.as_dict()
    assert ia.stats.as_dict() == ib.stats.as_dict()
    assert pa.bursts == pb.bursts
    assert pa.filter.resets_by_reason == pb.filter.resets_by_reason


# ------------------------------------------------------------------------------------------ E1: bit identity
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_v2_equals_v1_at_rest_20s(seed):
    n = 375 * 20
    a, b = _run("v1", n, seed=seed), _run("v2", n, seed=seed)
    _assert_same(a, b)
    assert a[1].stats.fifo_resets == 0 and len(a[3]) == n


@pytest.mark.parametrize("name", ["ardupilot-1125", "ardupilot-375"])
def test_v2_equals_v1_with_host_jitter_and_stalls(name):
    def mk():
        rng = random.Random(9)
        return dict(jitter=lambda: rng.uniform(0.0, 0.004), stall_at={150, 200, 201, 300})
    a, b = _run("v1", 375 * 8, name=name, **mk()), _run("v2", 375 * 8, name=name, **mk())
    _assert_same(a, b)
    if name == "ardupilot-1125":  # 80 ms > 37 ms FIFO depth at 1125 Hz (at 375 Hz the 112 ms FIFO holds)
        assert a[1].stats.fifo_resets >= 2 and a[1].stats.dropped > 0
        assert any((s.meta or {}).get("chain_reset") == "fifo_reset" for s in b[3])


def test_v2_equals_v1_with_read_errors_split_frames_and_misalignment():
    def hook(n, sim):
        if n in (50, 300):
            sim.fifo_fail_reads = 1  # the next FIFO data read pops half, then fails -> read error + resync
        if n in (120, 121, 600):
            sim.split_next_frame = True  # a half-written frame at the count read
        if n == 800:
            sim.fifo += b"\x01\x02\x03"  # lost alignment -> misaligned resync
    a, b = _run("v1", 375 * 6, fault_hook=hook), _run("v2", 375 * 6, fault_hook=hook)
    _assert_same(a, b)
    st = a[1].stats
    assert st.read_errors == 2 and st.fifo_resets >= 3


def test_v2_equals_v1_with_saturated_and_dead_frames():
    kw = dict(sim_cls=FaultSim, sim_kw=dict(sat={100, 101, 102, 503, 1500, 1501, 4000}, dead={700, 701, 2222},
                                            ones={3000, 3001, 3002, 3003}))
    a, b = _run("v1", 375 * 6, **kw), _run("v2", 375 * 6, **kw)
    _assert_same(a, b)
    metas = [s.meta for s in b[3]]
    assert any(m.get("saturated") for m in metas) and any(m.get("bus_suspect") for m in metas)
    assert any(s.valid & VALID_ACCEL == 0 for s in b[3]) and any(s.valid == 0 for s in b[3])
    assert b[0].filter.resets_by_reason["invalid_sample"] > 0
    assert any(s.valid & VALID_GYRO == 0 for s in b[3])


def test_v2_equals_v1_with_slow_chip_reanchors():
    a, b = _run("v1", 375 * 20, odr_hz=1080.0), _run("v2", 375 * 20, odr_hz=1080.0)
    _assert_same(a, b)
    assert a[1].stats.timestamp_reanchors > 10 and b[0].filter.reanchor_continued > 10


def test_v2_equals_v1_with_selftest_square_wave():
    from tiny_aero.stimulus import StimulusControl

    def mk():
        box = {"text": "off"}
        ctl = StimulusControl("/x", poll_s=0.02, reader=lambda _p: box["text"])

        def schedule(i):
            if i == 300:
                box["text"] = "square 8"
            if i == 2000:
                box["text"] = "off"
        return dict(stimulus=ctl, schedule=schedule)
    a, b = _run("v1", 375 * 8, **mk()), _run("v2", 375 * 8, **mk())
    _assert_same(a, b)
    lab = [s.meta["stimulus"] for s in b[3]]
    assert sum(lab) > 100 and lab[:250] == [0] * 250
    assert b[3][0].source == "icm20948-spi+selftest+chain-ardupilot-1125"


def test_v2_equals_v1_with_other_drain_cadences_and_event_log(capsys):
    for drain in (4, 12):
        a = _run("v1", 375 * 4, drain=drain, stall_at={100})
        b = _run("v2", 375 * 4, drain=drain, stall_at={100}, event_log=True)
        _assert_same(a, b)
        assert b[4]["fifo_drain_samples"] == drain
    err = capsys.readouterr().err
    lines = [json.loads(ln.split("FIFO event: ", 1)[1]) for ln in err.splitlines() if "FIFO event: " in ln]
    resets = [e for e in lines if e["kind"] == "fifo_reset"]
    assert resets and all(e["reason"] == "overflow" for e in resets)
    assert all(e["since_prev_drain_ms"] > 37.0 for e in resets)  # the stall itself is visible
    assert all(e["fifo_count"] is not None and "t" in e for e in resets)


def test_event_log_does_not_change_the_v1_output(capsys):
    a = _run("v1", 375 * 3, stall_at={60}, event_log=False)
    b = _run("v1", 375 * 3, stall_at={60}, event_log=True)
    assert [(s.t_mono, s.vector(), s.valid, s.meta) for s in a[3]] == [(s.t_mono, s.vector(), s.valid, s.meta)
                                                                       for s in b[3]]
    assert a[4] == b[4]
    assert "FIFO event" in capsys.readouterr().err
    assert len(b[1].fifo_events) == b[1].stats.fifo_resets and not a[1].fifo_events


# ------------------------------------------------------------------------------------------ fused filter == push
@pytest.mark.parametrize("name", ["ardupilot-1125", "ardupilot-375"])
def test_push_burst_equals_push_loop_with_random_flags(name):
    spec = CHAIN_SPECS[name]
    fs = spec.chip_rate_hz
    p = 1.0 / fs
    sa, sg = Icm20948Config().accel_scale, Icm20948Config().gyro_scale
    rng = random.Random(11)
    f1, f2 = ChainFilter(spec, fs), ChainFilter(spec, fs)
    o1, o2 = [], []
    t_anchor, i_anchor, idx = 100.0, 0, 0
    for burst in range(400):
        n = rng.randint(1, 42)
        if rng.random() < 0.05:  # forward timeline jump without marker -> gap inside the fused loop
            t_anchor += rng.choice([2.0, 5.0]) * p
        vals = [rng.randint(-2000, 2000) for _ in range(6 * n)]
        flagged = {}
        for k in range(n):
            u = rng.random()
            if u < 0.02:
                flagged[k] = (0, {"temp_c": 30.0, "bus_suspect": True})
            elif u < 0.04:
                flagged[k] = (VALID_ALL & ~VALID_ACCEL, {"temp_c": 30.0, "saturated": True})
            elif u < 0.05:
                flagged[k] = (VALID_ALL, {"temp_c": 30.0, "fifo_reset": "overflow", "fifo_lost": 3})
            elif u < 0.06:
                flagged[k] = (VALID_ALL, {"temp_c": 30.0, "timestamp_reanchor": True})

        def clean_meta(k):
            return {"temp_c": 30.0, "stimulus": k % 2, "stimulus_mode": "square:8Hz"}

        o2 += f2.push_burst(vals, n, sa, sg, t_anchor, idx, i_anchor, p, flagged, clean_meta)
        for k in range(n):
            t = t_anchor + (idx + k - i_anchor) * p
            x = tuple(vals[6 * k + c] * (sa if c < 3 else sg) for c in range(6))
            v, m = flagged.get(k, (VALID_ALL, clean_meta(k)))
            r = f1.push(t, x, v, m)
            if r is not None:
                o1.append(r)
        idx += n
    assert len(o1) == len(o2) > 1000
    assert o1 == o2  # t, y (exact), valid, meta
    assert (f1.resets_by_reason, f1.partial_dropped, f1.reanchor_continued) == \
        (f2.resets_by_reason, f2.partial_dropped, f2.reanchor_continued)
    assert f1.resets_by_reason["gap"] > 0 and f1.resets_by_reason["fifo_reset"] > 0


# ------------------------------------------------------------------------------------------ fast drain I/O
def test_fast_drain_uses_two_ioctls_per_drain_and_reads_temperature_once_per_second():
    res = {}
    for impl in ("v1", "v2"):
        prov, inner, sim, out, _ = _run(impl, 375 * 10, sim_cls=CountingSim)
        res[impl] = (sim.ioctls, sim.transfers, prov.bursts, inner.stats.samples)
    (io1, tr1, b1, n1), (io2, tr2, b2, n2) = res["v1"], res["v2"]
    assert b1 == b2 and n1 == n2
    # after start-up: v1 = status + count + frames + temperature = 4 per drain; v2 = 2 per drain (+1 transfer / s)
    assert io2 < 0.55 * io1
    assert 1.9 * b2 <= io2 - 60 <= 2.1 * b2 + 60  # init writes are the same for both (< 60 calls)
    assert tr1 - tr2 >= 0.9 * b1  # temperature transfer dropped from (almost) every drain


def test_temperature_meta_in_fast_mode_is_refreshed_at_most_every_interval():
    clock = SimClock()
    sim = SimIcm20948(clock, seed=0, phase=0.37)
    temps = iter(range(0, 10 ** 6, 334))
    orig = sim._read_block

    def read_block(reg, n):
        if sim.bank == 0 and reg == icm.REG_TEMP_OUT_H:
            v = next(temps)
            return bytes([(v >> 8) & 0xFF, v & 0xFF])[:n]
        return orig(reg, n)
    sim._read_block = read_block
    cfg = CHAIN_SPECS["ardupilot-1125"].chip_config(fifo_fast=True, temp_interval_s=0.5)
    inner = Icm20948Provider(cfg, transport=sim, clock=clock, sleep=clock.sleep, settle_sleep=clock.sleep)
    prov = SensorChainProvider(inner, CHAIN_SPECS["ardupilot-1125"], impl="v2")
    with prov:
        out = [prov.read() for _ in range(375 * 4)]
    distinct = sorted({s.meta["temp_c"] for s in out})
    assert 7 <= len(distinct) <= 9  # 4 s / 0.5 s (+ the first read)


def test_spidev_xfer_multi_builds_one_message_with_cs_change_between_transfers():
    calls = []

    def fake_ioctl(fd, req, arr):
        n = len(arr)
        calls.append((req, n, [(arr[k].len, arr[k].cs_change, arr[k].speed_hz) for k in range(n)]))
        for k in range(n):  # echo tx + 1 into rx
            data = ctypes.string_at(arr[k].tx_buf, arr[k].len)
            ctypes.memmove(arr[k].rx_buf, bytes((b + 1) & 0xFF for b in data), arr[k].len)
        return 0

    tr = object.__new__(SpidevTransport)
    tr._fd, tr._ioctl, tr.speed_hz, tr.bits_per_word = 99, fake_ioctl, 7_000_000, 8
    rx = tr.xfer_multi([b"\x9b\x00", b"\xf0\x00\x00", b"\xb9\x00\x00"])
    assert rx == [b"\x9c\x01", b"\xf1\x01\x01", b"\xba\x01\x01"]
    req, n, items = calls[0]
    assert req == icm.SPI_IOC_MESSAGE(3) and n == 3
    assert items == [(2, 1, 7_000_000), (3, 1, 7_000_000), (3, 0, 7_000_000)]
    big = bytes([0xF2]) + bytes(96)
    assert tr.xfer_multi([big]) == [bytes([0xF3]) + b"\x01" * 96]  # buffers reused, one transfer: no cs_change
    assert calls[1][1] == 1 and calls[1][2] == [(97, 0, 7_000_000)]
    assert ctypes.sizeof(SpiIocTransfer) == 32
    tr._fd = None
    with pytest.raises(OSError):
        tr.xfer_multi([b"\x00"])


def test_base_transport_xfer_multi_falls_back_to_xfer():
    class T(icm.SpiTransport):
        def xfer(self, tx):
            return bytes(len(tx))
    assert T().xfer_multi([b"ab", b"c"]) == [b"\x00\x00", b"\x00"]


# ------------------------------------------------------------------------------------------ defaults unchanged
def test_defaults_unchanged_dlpf_and_v1():
    d = Icm20948Config()
    assert (d.read_mode, d.fifo_fast, d.fifo_drain_samples, d.accel_dlpf, d.gyro_dlpf) == ("poll", False, 8, 4, 3)
    assert CHAIN_SPECS["ardupilot-1125"].chip_config().fifo_fast is False
    with pytest.raises(ValueError):
        Icm20948Config(temp_interval_s=0)


def test_v2_needs_a_fifo_icm_provider():
    clock = SimClock()
    poll = Icm20948Provider(Icm20948Config(), transport=SimIcm20948(clock), clock=clock, sleep=clock.sleep)
    with pytest.raises(ValueError):
        SensorChainProvider(poll, CHAIN_SPECS["ardupilot-1125"], impl="v2")
    with pytest.raises(ValueError):
        SensorChainProvider(poll, CHAIN_SPECS["ardupilot-1125"], impl="v3")
    fifo = Icm20948Provider(Icm20948Config(read_mode="fifo"), transport=SimIcm20948(clock), clock=clock,
                            sleep=clock.sleep, settle_sleep=clock.sleep)
    with fifo:
        with pytest.raises(RuntimeError):  # raw bursts only when asked for before open()
            fifo.read_raw_burst()


@pytest.mark.parametrize("mode", ["poll", "fifo"])
def test_dlpf_paths_ignore_the_chain_v2_settings(monkeypatch, mode):
    """$TINY_AERO_CHAIN_IMPL / _FIFO_DRAIN_SAMPLES / _SWITCH_INTERVAL_MS only reach the software chains."""
    from tiny_aero import cli

    ns = types.SimpleNamespace(device="/dev/null", spi_hz=1_000_000, imu_read_mode=mode, sensor_chain="dlpf")
    monkeypatch.setenv("TINY_AERO_DRY_RUN", "1")
    base = cli.make_live_source(375.0, ns)
    monkeypatch.setenv("TINY_AERO_CHAIN_IMPL", "v2")
    monkeypatch.setenv("TINY_AERO_FIFO_DRAIN_SAMPLES", "12")
    monkeypatch.setenv("TINY_AERO_SWITCH_INTERVAL_MS", "1")
    import sys

    before = sys.getswitchinterval()
    p = cli.make_live_source(375.0, ns)
    assert type(p) is Icm20948Provider and p.config == base.config and not p.config.fifo_fast
    assert p.config.fifo_drain_samples == 8 and sys.getswitchinterval() == before


def test_cli_chain_settings_select_v2(monkeypatch, capsys):
    from tiny_aero import cli

    ns = types.SimpleNamespace(device="/dev/null", spi_hz=7_000_000, imu_read_mode="fifo",
                               sensor_chain="ardupilot-1125")
    monkeypatch.setenv("TINY_AERO_DRY_RUN", "1")
    p = cli.make_live_source(375.0, ns)
    assert p.impl == "v1" and not p.inner.config.fifo_fast  # default stays the ADR-0023 code
    monkeypatch.setenv("TINY_AERO_CHAIN_IMPL", "v2")
    monkeypatch.setenv("TINY_AERO_FIFO_DRAIN_SAMPLES", "12")
    p = cli.make_live_source(375.0, ns)
    assert p.impl == "v2" and p.inner.config.fifo_fast and p.inner.config.fifo_drain_samples == 12
    assert "sensor chain impl: v2" in capsys.readouterr().err
    with p:
        s = p.read()
        st = p.sensor_stats.as_dict()
    assert s is not None and st["chain_impl_v2"] == 1 and st["fifo_drain_samples"] == 12 and st["spi_hz"] == 7_000_000
    for bad in ("0", "13", "x"):
        monkeypatch.setenv("TINY_AERO_FIFO_DRAIN_SAMPLES", bad)
        with pytest.raises(SystemExit):
            cli.chain_settings()
    monkeypatch.setenv("TINY_AERO_FIFO_DRAIN_SAMPLES", "8")
    monkeypatch.setenv("TINY_AERO_CHAIN_IMPL", "v9")
    with pytest.raises(SystemExit):
        cli.chain_settings()
    monkeypatch.setenv("TINY_AERO_CHAIN_IMPL", "v2")
    monkeypatch.setenv("TINY_AERO_SWITCH_INTERVAL_MS", "-1")
    with pytest.raises(SystemExit):
        cli.chain_settings()


# ------------------------------------------------------------------------------------------ board helper / script
def _v2h():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts" / "board_chain_v2_check.py"
    spec = importlib.util.spec_from_file_location("board_chain_v2_check", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pre(spi, drain, cpu, resets=0, read_errors=0, dropped=0, rate=375.2, g=9.81, bus=0, sat=0):
    return {"spi_hz": spi, "drain": drain, "cpu_percent_of_one_core": cpu, "output_rate_hz": rate,
            "mean_abs_accel_ms2": g, "bus_suspect_outputs": bus, "saturated_outputs": sat,
            "sensor_stats": {"fifo_resets": resets, "read_errors": read_errors, "dropped": dropped}}


def test_preregistered_selection_rule():
    h = _v2h()
    assert h.SPI_GRID == (1_000_000, 4_000_000, 7_000_000) and h.DRAIN_GRID == (8, 12)
    assert h.CPU_TIE_POINTS == 1.0 and h.GRAVITY_RANGE == (9.0, 10.6) and h.RATE_TOL == 0.01
    rows = [_pre(1_000_000, 8, 30.0), _pre(1_000_000, 12, 28.0), _pre(4_000_000, 8, 22.5),
            _pre(4_000_000, 12, 21.0), _pre(7_000_000, 8, 20.4), _pre(7_000_000, 12, 20.0)]
    c = h.choose(rows)
    assert (c["spi_hz"], c["drain"], c["clean"]) == (4_000_000, 12, True)  # 21.0 within 1 point of 20.0
    rows[3] = _pre(4_000_000, 12, 21.5)
    assert (h.choose(rows)["spi_hz"], h.choose(rows)["drain"]) == (7_000_000, 8)  # tie -> lower SPI, then drain 8
    for bad in (dict(resets=1), dict(read_errors=1), dict(dropped=3), dict(rate=370.0), dict(g=8.0), dict(g=11.0),
                dict(bus=1), dict(sat=2)):
        assert not h.prerun_clean(_pre(7_000_000, 8, 10.0, **bad)), bad
    # nothing clean -> fewest problems, then lowest CPU
    rows = [_pre(1_000_000, 8, 30.0, resets=2), _pre(4_000_000, 8, 25.0, resets=1, read_errors=1),
            _pre(7_000_000, 8, 22.0, resets=1)]
    c = h.choose(rows)
    assert (c["spi_hz"], c["clean"]) == (7_000_000, False) and "no clean" in c["reason"]
    assert h.choose([])["spi_hz"] is None


def test_selection_records_incomplete_prerun_grid(tmp_path):
    import json

    h = _v2h()
    full = [_pre(s, d, 20.0 + i) for i, (s, d) in enumerate((s, d) for s in h.SPI_GRID for d in h.DRAIN_GRID)]
    c = h.choose(full)
    assert c["prerun_grid_complete"] and c["grid_missing"] == [] and c["grid_points"] == 6
    # 7 MHz / drain 12 crashed (no file) and 7 MHz / drain 8 has no CPU figure: both listed, never chosen
    rows = [r for r in full if r["spi_hz"] != 7_000_000] + [{**_pre(7_000_000, 8, 1.0), "cpu_percent_of_one_core": None}]
    c = h.choose(rows)
    assert not c["prerun_grid_complete"] and c["spi_hz"] != 7_000_000
    assert c["grid_missing"] == [{"spi_hz": 7_000_000, "drain": 8}, {"spi_hz": 7_000_000, "drain": 12}]
    assert h.choose([])["grid_missing"] and not h.choose([])["prerun_grid_complete"]
    for r in rows:
        if r["cpu_percent_of_one_core"] is not None:
            (tmp_path / f"prerun_{r['spi_hz']}_{r['drain']}.json").write_text(json.dumps(r))
    assert h.main(["choose", str(tmp_path)]) == 0
    sel = json.loads((tmp_path / "secim.json").read_text())
    assert not sel["prerun_grid_complete"] and len(sel["grid_missing"]) == 2


def test_v2_verdict_reuses_adr0023_rule_and_checks_v2_settings(tmp_path):
    import json

    h = _v2h()
    summ = {"kind": "summary", "invalid_windows": 0, "elapsed_s": 600.2, "error": None,
            "sensor_stats": {"fifo_resets": 0, "read_errors": 0, "dropped": 0, "chain_impl_v2": 1, "fifo_fast": 1,
                             "spi_hz": 7_000_000, "fifo_drain_samples": 12}}
    for chain, cpu, st in (("dlpf", 31.5, {"fifo_resets": 0, "read_errors": 0}), ("ardupilot-1125", 41.0, None)):
        (tmp_path / f"rest_{chain}_ozet.json").write_text(json.dumps({
            "kaynak": "icm20948-spi", "pencere": 7000, "bosta_orani": 1.0, "olculen_hiz_hz": 376.0,
            "olay_durumlari": {"NORMAL": 1}}))
        s = dict(summ) if st is None else {**summ, "sensor_stats": st}
        (tmp_path / f"rest_{chain}.jsonl").write_text(json.dumps(s) + "\n")
        (tmp_path / f"cpu_{chain}.json").write_text(json.dumps({"cpu_percent_of_one_core": cpu, "wall_s": 608}))
    (tmp_path / "selftest_ardupilot-1125_ozet.json").write_text(json.dumps({
        "segments": [{"required": True, "device_anomaly_latency_s": 0.3, "episode_end_after_off_s": 0.4}],
        "device_false_episodes_at_rest": 0, "backend": "tidl", "error": None, "sensor_problems": []}))
    (tmp_path / "selftest_ardupilot-1125_rc.txt").write_text("0\n")
    (tmp_path / "secim.json").write_text(json.dumps({"spi_hz": 7_000_000, "drain": 12}))
    (tmp_path / "rest_dlpf_konsol.txt").write_text(
        'x\n[tiny-aero] FIFO event: {"kind": "fifo_reset", "reason": "overflow", "since_prev_drain_ms": 51.2}\n')
    v, *_ = h.judge_v2(tmp_path)
    assert v["pass"] and all(v["checks"].values()) and all(v["checks_adr0027"].values())
    assert h.main(["verdict", str(tmp_path)]) == 0
    k = json.loads((tmp_path / "karar.json").read_text())
    assert k["fifo_events"]["rest_dlpf_konsol"]["counts"] == {"fifo_reset:overflow": 1}
    assert k["fifo_events"]["rest_dlpf_konsol"]["since_prev_drain_ms"] == [51.2]
    assert k["prerun_grid_complete"] is None  # old-style secim.json: unknown, and not part of the pass rule
    (tmp_path / "secim.json").write_text(json.dumps({"spi_hz": 7_000_000, "drain": 12, "prerun_grid_complete": False,
                                                     "grid_missing": [{"spi_hz": 1_000_000, "drain": 8}]}))
    assert h.main(["verdict", str(tmp_path)]) == 0  # informational only: an incomplete grid does not fail the check
    k = json.loads((tmp_path / "karar.json").read_text())
    assert k["prerun_grid_complete"] is False and k["prerun_grid_missing"] == [{"spi_hz": 1_000_000, "drain": 8}]
    (tmp_path / "secim.json").write_text(json.dumps({"spi_hz": 7_000_000, "drain": 12}))
    # CPU threshold unchanged: dlpf + 10 points
    (tmp_path / "cpu_ardupilot-1125.json").write_text(json.dumps({"cpu_percent_of_one_core": 41.6, "wall_s": 608}))
    v, *_ = h.judge_v2(tmp_path)
    assert not v["pass"] and not v["checks"]["cpu_le_dlpf_plus_10"]
    (tmp_path / "cpu_ardupilot-1125.json").write_text(json.dumps({"cpu_percent_of_one_core": 41.0, "wall_s": 608}))
    # a run that is not v2, or not with the chosen settings, does not count
    (tmp_path / "secim.json").write_text(json.dumps({"spi_hz": 4_000_000, "drain": 12}))
    v, *_ = h.judge_v2(tmp_path)
    assert not v["pass"] and not v["checks_adr0027"]["candidate_uses_chosen_settings"]
    (tmp_path / "secim.json").write_text(json.dumps({"spi_hz": 7_000_000, "drain": 12}))
    s = {**summ, "sensor_stats": {**summ["sensor_stats"], "chain_impl_v2": None}}
    (tmp_path / "rest_ardupilot-1125.jsonl").write_text(json.dumps(s) + "\n")
    v, *_ = h.judge_v2(tmp_path)
    assert not v["pass"] and not v["checks_adr0027"]["candidate_is_v2"]
    assert h.main(["verdict", str(tmp_path), "--quick"]) == 3


def test_prerun_on_the_dry_run_simulator(tmp_path, monkeypatch):
    import json

    h = _v2h()
    monkeypatch.setenv("TINY_AERO_DRY_RUN", "1")
    # cmd_prerun sets these in os.environ (the event log with setdefault). setenv + delenv makes monkeypatch
    # record them (delenv alone records nothing for an absent variable), so they are removed again afterwards
    # and later tests do not run with the FIFO event log switched on
    for k in ("TINY_AERO_CHAIN_IMPL", "TINY_AERO_FIFO_DRAIN_SAMPLES", "TINY_AERO_FIFO_EVENT_LOG"):
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)
    out = tmp_path / "prerun_7000000_12.json"
    assert h.main(["prerun", "--spi-hz", "7000000", "--drain", "12", "--seconds", "1.0", "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["source"].startswith("dryrun-sim:") and not r["is_board"]
    assert r["sensor_stats"]["chain_impl_v2"] == 1 and r["sensor_stats"]["fifo_drain_samples"] == 12
    assert r["outputs"] > 200 and 9.0 < r["mean_abs_accel_ms2"] < 10.6
    assert h.main(["choose", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "secim.json").read_text())["drain"] == 12


def test_board_chain_v2_script_usage_and_rules():
    import subprocess
    from pathlib import Path

    sh = Path(__file__).resolve().parents[1] / "scripts" / "board_chain_v2_check.sh"
    r = subprocess.run(["bash", str(sh), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "ADR-0027" in r.stdout and "--dry-run" in r.stdout and "45 dk" in r.stdout
    assert subprocess.run(["bash", str(sh), "--nope"], capture_output=True, text=True).returncode == 2
    text = sh.read_text()
    assert "REST_CAND=600" in text and "REST_REF=600" in text and "PRE_S=40" in text and "/boot" in text
    assert 'SPIS="1000000 4000000 7000000"' in text and 'DRAINS="8 12"' in text
    assert "TINY_AERO_FIFO_EVENT_LOG=1" in text and "zincir_v2_prova" in text and "o1_" in text
    # full-session budget (ADR-0027: <= 45 min): pre-run grid + two 600 s rest runs + learn/self-test, with
    # generous start-up allowances (TIDL open ~30 s per live process, ~5 s per pre-run process)
    budget_s = 6 * (40 + 5) + 2 * (600 + 30) + (30 + 30) + (55 + 5 + 30) + 120
    assert budget_s <= 45 * 60
    low = text.lower()
    assert "claude" not in low and "anthropic" not in low


def test_profile_records_commit_and_src_hash(tmp_path, monkeypatch):
    import importlib.util
    import json
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "scripts" / "chain_v2_profile.py"
    spec = importlib.util.spec_from_file_location("chain_v2_profile", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "_git", lambda: "unknown")  # as in a container without .git
    monkeypatch.delenv("TINY_AERO_GIT_COMMIT", raising=False)
    assert mod.git_commit() == "unknown" and mod.git_commit("abc1234") == "abc1234"
    monkeypatch.setenv("TINY_AERO_GIT_COMMIT", "def5678")
    assert mod.git_commit() == "def5678" and mod.git_commit("abc1234") == "abc1234"
    src = tmp_path / "src"
    (src / "pkg").mkdir(parents=True)
    (src / "pkg" / "a.py").write_text("x = 1\n")
    h1 = mod.src_tree_sha256(src)
    assert h1 == mod.src_tree_sha256(src) and len(h1) == 64
    (src / "pkg" / "a.py").write_text("x = 2\n")
    assert mod.src_tree_sha256(src) != h1
    out = tmp_path / "p.json"
    assert mod.main(["--out", str(out), "--seconds", "0.2", "--repeats", "1", "--git-commit", "abc1234"]) == 0
    r = json.loads(out.read_text())
    assert r["git_commit"] == "abc1234" and r["src_tree_sha256"] == mod.src_tree_sha256()
