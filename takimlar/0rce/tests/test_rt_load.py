"""ADR-0031: opt-in real-time options for live, the CPU load generator, the scorer and the board helpers.

Nothing here needs a board, root or the network. Real-time calls are monkeypatched (macOS has no sched_*; on Linux
CI the process is not root); the live dry run uses the simulated IMU (TINY_AERO_DRY_RUN=1). The scorer runs on
synthetic logs. No test reads the official test set."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import rt_load_score as rs  # noqa: E402
from tiny_aero import cli, rt  # noqa: E402
from tiny_aero.runtime import RuntimeStats  # noqa: E402

BASE_SUMMARY_KEYS = {"samples", "windows", "invalid_windows", "peak_rss_mb", "elapsed_s", "infer_mean_ms",
                     "infer_p95_ms", "infer_p99_ms", "e2e_mean_ms", "e2e_p95_ms", "e2e_p99_ms"}
NEW_KEYS = {"hop_ms", "deadline_misses", "win_max_ms", "queue_depth_max", "win_mean_ms", "win_p50_ms", "win_p99_ms",
            "e2e_p50_ms", "e2e_max_ms"}


@pytest.fixture
def restore_signals():
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    yield
    for s, h in old.items():
        signal.signal(s, h)


# ------------------------------------------------------------------------------------------------ parsing
@pytest.mark.parametrize("text,want", [("3", [3]), ("2,3", [2, 3]), ("0-2", [0, 1, 2]), ("0-1,3", [0, 1, 3]),
                                       (" 3 , 1 ", [1, 3]), ("2,2", [2])])
def test_parse_cpu_list(text, want):
    assert rt.parse_cpu_list(text) == want


@pytest.mark.parametrize("text", ["", "a", "-1", "3-1", "1,,2", "1-", "1.5"])
def test_parse_cpu_list_rejects(text):
    with pytest.raises(ValueError):
        rt.parse_cpu_list(text)


def test_live_flags_default_off_and_parse():
    a = cli.build_parser().parse_args(["live"])
    assert a.cpu_affinity is None and a.rt_priority is None and a.latency_stats is False and a.resource_interval == 0
    assert not cli.rt_requested(a) and cli.apply_live_rt(a) is None
    a = cli.build_parser().parse_args(["live", "--cpu-affinity", "2,3", "--rt-priority", "50", "--resource-interval",
                                       "5"])
    assert a.cpu_affinity == [2, 3] and a.rt_priority == 50 and a.resource_interval == 5.0
    assert cli.rt_requested(a)
    assert cli.rt_requested(cli.build_parser().parse_args(["live", "--latency-stats"]))


@pytest.mark.parametrize("argv", [["--rt-priority", "0"], ["--rt-priority", "100"], ["--rt-priority", "x"],
                                  ["--cpu-affinity", "x"], ["--cpu-affinity", "-1"], ["--resource-interval", "-1"]])
def test_live_flags_rejected(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.build_parser().parse_args(["live", *argv])
    assert e.value.code == 2


@pytest.mark.parametrize("cmd", ["replay", "synth", "evaluate", "serve"])
def test_other_commands_do_not_get_the_flags(cmd):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([cmd, "--rt-priority", "50"] + (["--input", "x.csv"] if cmd == "replay" else []))


# ------------------------------------------------------------------------------------ apply (monkeypatched)
def test_unsupported_platform_is_reported_not_fatal(monkeypatch):
    for name in ("sched_setaffinity", "sched_getaffinity", "sched_setscheduler", "SCHED_FIFO"):
        monkeypatch.delattr(os, name, raising=False)
    out = rt.apply_rt_settings([3], 50)
    assert out["cpu_affinity"]["applied"] is False and "unsupported" in out["cpu_affinity"]["error"]
    assert out["rt_priority"]["applied"] is False and "unsupported" in out["rt_priority"]["error"]
    lines = rt.describe(out)
    assert len(lines) == 2 and all("NOT applied" in x and "continuing without" in x for x in lines)


def test_permission_denied_is_reported_not_fatal(monkeypatch):
    def deny(*_a):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "sched_setaffinity", deny, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _p: {0, 1, 2, 3}, raising=False)
    monkeypatch.setattr(os, "sched_setscheduler", deny, raising=False)
    monkeypatch.setattr(os, "SCHED_FIFO", 1, raising=False)
    monkeypatch.setattr(os, "sched_param", lambda p: p, raising=False)
    monkeypatch.delattr(os, "sched_getscheduler", raising=False)
    out = rt.apply_rt_settings([3], 50)
    assert out["cpu_affinity"]["applied"] is False and "permission denied" in out["cpu_affinity"]["error"]
    assert out["cpu_affinity"]["effective"] == [0, 1, 2, 3]
    assert out["rt_priority"]["applied"] is False and "CAP_SYS_NICE" in out["rt_priority"]["error"]


def test_invalid_cpu_is_reported(monkeypatch):
    def einval(_p, _cpus):
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(os, "sched_setaffinity", einval, raising=False)
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    out = rt.apply_cpu_affinity([64])
    assert out["applied"] is False and "Invalid argument" in out["error"]


def test_success_records_effective_settings(monkeypatch):
    state = {}
    monkeypatch.setattr(os, "sched_setaffinity", lambda _p, c: state.update(aff=set(c)), raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _p: state["aff"], raising=False)
    monkeypatch.setattr(os, "SCHED_FIFO", 1, raising=False)
    monkeypatch.setattr(os, "SCHED_OTHER", 0, raising=False)
    monkeypatch.setattr(os, "sched_param", lambda p: p, raising=False)
    monkeypatch.setattr(os, "sched_setscheduler", lambda _p, pol, prm: state.update(pol=pol, prio=prm), raising=False)
    monkeypatch.setattr(os, "sched_getscheduler", lambda _p: state["pol"], raising=False)

    class Param:
        sched_priority = 50

    monkeypatch.setattr(os, "sched_getparam", lambda _p: Param(), raising=False)
    monkeypatch.setattr(rt, "_other_thread_ids", lambda: [])
    out = rt.apply_rt_settings([3], 50)
    assert out["cpu_affinity"] == {"requested": [3], "applied": True, "effective": [3], "error": None,
                                   "other_threads": 0, "other_threads_applied": 0, "other_thread_errors": []}
    assert out["rt_priority"]["applied"] and out["rt_priority"]["effective_policy"] == "SCHED_FIFO"
    assert out["rt_priority"]["effective_priority"] == 50
    assert rt.describe(out)[0].startswith("[tiny-aero] CPU affinity: [3]")


def test_settings_reach_threads_that_already_run(monkeypatch):
    """sched_setaffinity(0)/sched_setscheduler(0) change the caller only: existing threads (e.g. a BLAS pool started
    at numpy import) get the same setting one by one, and the counts go to the log."""
    calls = []

    def set_aff(tid, cpus):
        if tid == 12:
            raise ProcessLookupError(3, "No such process")  # ended meanwhile: not counted
        calls.append(("aff", tid, frozenset(cpus)))

    def set_sched(tid, pol, prm):
        if tid == 13:
            raise PermissionError(1, "Operation not permitted")
        calls.append(("rt", tid, pol, prm))

    monkeypatch.setattr(os, "sched_setaffinity", set_aff, raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _p: {3}, raising=False)
    monkeypatch.setattr(os, "sched_setscheduler", set_sched, raising=False)
    monkeypatch.setattr(os, "SCHED_FIFO", 1, raising=False)
    monkeypatch.setattr(os, "sched_param", lambda p: p, raising=False)
    monkeypatch.delattr(os, "sched_getscheduler", raising=False)
    monkeypatch.setattr(rt, "_other_thread_ids", lambda: [11, 12, 13])
    out = rt.apply_rt_settings([3], 50)
    aff, pri = out["cpu_affinity"], out["rt_priority"]
    assert ("aff", 0, frozenset({3})) in calls and ("aff", 11, frozenset({3})) in calls
    assert (aff["other_threads"], aff["other_threads_applied"]) == (2, 2)
    assert (pri["other_threads"], pri["other_threads_applied"]) == (3, 2) and "tid 13" in pri["other_thread_errors"][0]
    lines = rt.describe(out)
    assert "also 2 already running thread(s)" in lines[0] and "only 2/3" in lines[1]


def test_other_threads_not_touched_when_the_main_thread_fails(monkeypatch):
    def deny(*_a):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "sched_setaffinity", deny, raising=False)
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(rt, "_other_thread_ids", lambda: pytest.fail("must not be called"))
    out = rt.apply_cpu_affinity([3])
    assert out["applied"] is False and "other_threads" not in out


def test_other_thread_ids_excludes_the_caller():
    ids = rt._other_thread_ids()
    if not Path("/proc/self/task").is_dir():
        assert ids is None
        return
    import threading

    assert threading.get_native_id() not in ids


def test_high_rt_priority_warns(monkeypatch, capsys):
    monkeypatch.setattr(rt, "apply_rt_settings", lambda _c, _p: {"cpu_affinity": None, "rt_priority": None})
    a = cli.build_parser().parse_args(["live", "--rt-priority", "80"])
    cli.apply_live_rt(a)
    assert "above 50" in capsys.readouterr().err
    a = cli.build_parser().parse_args(["live", "--rt-priority", "50"])
    cli.apply_live_rt(a)
    assert "above 50" not in capsys.readouterr().err


def test_resource_sampler_fields():
    clock = iter([0.0, 0.5, 2.0])
    s = rt.ResourceSampler(1.0, clock=lambda: next(clock))
    assert not s.due()
    rec = s.sample()
    assert {"t_mono", "interval_s", "proc_cpu_pct", "rss_mb", "sys_cpu_pct", "loadavg", "threads"} <= set(rec)
    assert rec["interval_s"] == 2.0 and rec["proc_cpu_pct"] is not None


# ------------------------------------------------------------------------------------ summary keys
def test_summary_keys_unchanged_by_default():
    st = RuntimeStats()
    st.infer_ms.append(1.0)
    st.e2e_ms.append(2.0)
    assert set(st.summary()) == BASE_SUMMARY_KEYS


def test_latency_keys_are_added_only_when_tracked():
    st = RuntimeStats().track_latency(85.0)
    st.infer_ms.extend([1.0, 2.0])
    st.e2e_ms.extend([2.0, 3.0])
    for ms in (1.0, 2.0, 90.0):
        st.add_window_latency(ms)
    st.e2e_max_ms = 3.0
    out = st.summary()
    assert set(out) == BASE_SUMMARY_KEYS | NEW_KEYS
    assert out["deadline_misses"] == 1.0 and out["win_max_ms"] == 90.0 and out["hop_ms"] == 85.0
    assert out["win_p50_ms"] == 2.0


def test_e2e_max_is_not_the_start_value_when_all_e2e_are_negative():
    """O1 2026-12-16 yuk_cpu_varsayilan: sample timestamps ran ahead of the host clock, every e2e was negative and
    the summary reported e2e_max 0.00 (the start value). The max must be a measured value and the fault counted."""
    st = RuntimeStats().track_latency(85.0)
    st.add_window_latency(1.0)
    st.infer_ms.append(1.0)
    for v in (-700.0, -28000.0, -50000.0):
        st.e2e_ms.append(v)
        st.e2e_max_ms = max(st.e2e_max_ms, v)
        st.e2e_negative += 1 if v < 0 else 0
    out = st.summary()
    assert out["e2e_max_ms"] == -700.0
    assert out["e2e_negative"] == 3.0
    assert set(out) == BASE_SUMMARY_KEYS | NEW_KEYS | {"e2e_negative"}


def test_run_stream_counts_negative_e2e_from_future_timestamps(restore_signals):
    pytest.importorskip("onnxruntime")
    import dataclasses
    import io
    import time

    from tiny_aero.events import JsonlLogger
    from tiny_aero.inference import OnnxModel, default_model_dir
    from tiny_aero.runtime import run_stream
    from tiny_aero.sensors.synthetic import SyntheticProvider

    model = OnnxModel(default_model_dir(), backend="cpu")

    rate = model.manifest.sample_rate_hz
    ahead = time.monotonic() + 10.0  # sample timeline 10 s ahead of the host clock, spacing unchanged

    def future():
        with SyntheticProvider(mode="rest", n_samples=int(3 * rate), rate_hz=rate, seed=0) as prov:
            for s in prov:
                yield dataclasses.replace(s, t_mono=ahead + s.t_mono)

    stats = run_stream(future(), model, JsonlLogger(io.StringIO()), max_windows=3, latency_stats=True)
    out = stats.summary()
    assert out["e2e_max_ms"] < 0 and out["e2e_negative"] == 3.0


def test_run_stream_default_summary_has_no_new_keys(restore_signals):
    pytest.importorskip("onnxruntime")
    from tiny_aero.events import JsonlLogger
    from tiny_aero.inference import OnnxModel, default_model_dir
    from tiny_aero.runtime import run_stream
    from tiny_aero.sensors.synthetic import SyntheticProvider
    import io

    model = OnnxModel(default_model_dir(), backend="cpu")
    rate = model.manifest.sample_rate_hz
    for kw, want_new in (({}, False), ({"latency_stats": True, "resource_every_s": 1e-6}, True)):
        buf = io.StringIO()
        with SyntheticProvider(mode="rest", n_samples=int(2 * rate), rate_hz=rate, seed=0) as prov:
            run_stream(prov, model, JsonlLogger(buf), measure_e2e=False, **kw)
        recs = [json.loads(x) for x in buf.getvalue().splitlines()]
        summ = recs[-1]
        assert summ["kind"] == "summary"
        assert ("win_p99_ms" in summ) is want_new and ("hop_ms" in summ) is want_new
        assert any(r["kind"] == "resource" for r in recs) is want_new
        assert {"samples", "windows", "invalid_windows", "infer_p99_ms", "sensor_stats", "error"} <= set(summ)


def test_live_dry_run_records_settings_and_continues(monkeypatch, tmp_path, restore_signals):
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("TINY_AERO_DRY_RUN", "1")
    monkeypatch.delenv("TINY_AERO_IMU_READ_MODE", raising=False)
    for name in ("sched_setaffinity", "sched_setscheduler"):  # same result on every platform: not applied
        monkeypatch.delattr(os, name, raising=False)
    log = tmp_path / "live.jsonl"
    rc = cli.main(["live", "--backend", "cpu", "--seconds", "1.5", "--quiet", "--imu-read-mode", "fifo",
                   "--cpu-affinity", "0", "--rt-priority", "50", "--resource-interval", "0.2", "--log", str(log)])
    assert rc == 0
    recs = [json.loads(x) for x in log.read_text().splitlines()]
    assert [r["kind"] for r in recs[:2]] == ["identity", "rt_settings"]
    st = recs[1]
    assert st["imu_read_mode"] == "fifo" and st["stride"] == 32 and abs(st["hop_ms"] - 85.333) < 0.01
    assert st["cpu_affinity"]["applied"] is False and st["rt_priority"]["applied"] is False
    summ = recs[-1]
    assert summ["kind"] == "summary" and summ["error"] is None and NEW_KEYS - {"e2e_p50_ms", "e2e_max_ms"} <= set(summ)
    assert summ["rt"]["cpu_affinity"]["requested"] == [0]
    assert any(r["kind"] == "resource" for r in recs)


def test_live_dry_run_default_has_no_rt_records(monkeypatch, tmp_path, restore_signals):
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("TINY_AERO_DRY_RUN", "1")
    log = tmp_path / "live.jsonl"
    assert cli.main(["live", "--backend", "cpu", "--seconds", "1", "--quiet", "--log", str(log)]) == 0
    recs = [json.loads(x) for x in log.read_text().splitlines()]
    kinds = {r["kind"] for r in recs}
    assert "rt_settings" not in kinds and "resource" not in kinds
    assert not (NEW_KEYS & set(recs[-1])) and "rt" not in recs[-1]


# ------------------------------------------------------------------------------------------- cpu_load
def _wait_file(p: Path, timeout=30.0):
    t = time.monotonic()
    while time.monotonic() - t < timeout:
        if p.is_file() and p.read_text().strip():
            return True
        time.sleep(0.05)
    return False


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a reaped-later zombie still answers kill(0); ask ps for its state
    st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(st) and not st.startswith("Z")


def test_cpu_load_start_and_sigterm_stop(tmp_path):
    pidfile, out = tmp_path / "load.pid", tmp_path / "load.json"
    p = subprocess.Popen([sys.executable, str(SCRIPTS / "cpu_load.py"), "--procs", "2", "--cpus", "0", "--seconds",
                          "60", "--pidfile", str(pidfile), "--out", str(out)], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    try:
        assert _wait_file(pidfile)
        pids = [int(x) for x in pidfile.read_text().split()]
        assert pids[0] == p.pid and len(pids) == 3 and all(_alive(x) for x in pids[1:])
        p.send_signal(signal.SIGTERM)
        stdout, _ = p.communicate(timeout=20)
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode == 0
    assert not pidfile.exists()
    summ = json.loads(out.read_text())
    assert summ == json.loads(stdout)
    assert summ["procs"] == 2 and summ["stopped_by"] == "SIGTERM" and summ["cpus_requested"] == [0]
    assert len(summ["workers"]) == 2
    if hasattr(os, "sched_setaffinity"):
        assert summ["pinned"] is True
    else:
        assert summ["pinned"] is False and all("unsupported" in w["error"] for w in summ["workers"])
    deadline = time.monotonic() + 10
    while any(_alive(x) for x in pids[1:]) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not any(_alive(x) for x in pids[1:])


def test_cpu_load_stops_after_seconds(tmp_path):
    r = subprocess.run([sys.executable, str(SCRIPTS / "cpu_load.py"), "--procs", "1", "--seconds", "0.5"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0
    summ = json.loads(r.stdout)
    assert summ["stopped_by"] == "time" and summ["elapsed_s"] >= 0.5 and summ["pinned"] is False


@pytest.mark.parametrize("argv", [["--procs", "0"], ["--procs", "1", "--cpus", "x"], ["--procs", "1", "--seconds", "-1"]])
def test_cpu_load_rejects_bad_arguments(argv):
    r = subprocess.run([sys.executable, str(SCRIPTS / "cpu_load.py"), *argv], capture_output=True, text=True,
                       timeout=30)
    assert r.returncode == 2


# ------------------------------------------------------------------------------------------- scorer
MX = {"cekirdek_sayisi": 4, "cikarim_cekirdegi": 3, "yuk_cekirdekleri": [0, 1, 2], "yuk_surec": 3, "sure_s": 120.0,
      "rt_oncelik": 50, "okuma_kipi": "fifo", "adim": 32, "kuru_calistirma": False, "arka_uclar": ["tidl", "cpu"]}


def _rt_block(mode):
    if mode != "rt":
        return {"cpu_affinity": None, "rt_priority": None, "latency_stats": True, "resource_interval_s": 5.0,
                "imu_read_mode": "fifo", "sensor_chain": "dlpf", "stride": 32, "hop_ms": 85.333}
    th = {"other_threads": 2, "other_threads_applied": 2, "other_thread_errors": []}
    return {"cpu_affinity": {"requested": [3], "applied": True, "effective": [3], "error": None, **th},
            "rt_priority": {"requested": 50, "policy": "SCHED_FIFO", "applied": True, "effective_policy": "SCHED_FIFO",
                            "effective_priority": 50, "error": None, **th},
            "latency_stats": True, "resource_interval_s": 5.0, "imu_read_mode": "fifo", "sensor_chain": "dlpf",
            "stride": 32, "hop_ms": 85.333}


def _cell(folder: Path, cell: str, *, p99=3.0, invalid=0, gaps=0, fifo_resets=0, windows=1406, backend=None,
          source="icm20948-spi", board="T3 Gemstone O1 Obsidian", misses=0, rt_block=None, load=True):
    ld, be, mode = cell.split("_")
    blk = rt_block if rt_block is not None else _rt_block(mode)
    recs = [{"kind": "identity", "source": source, "board_model": board, "backend": backend or be},
            {"kind": "rt_settings", **blk}]
    recs += [{"kind": "window", "valid": False, "issues": ["timestamp_gap"]} for _ in range(gaps)]
    recs += [{"kind": "resource", "proc_cpu_pct": 30.0, "sys_cpu_pct": 80.0 if ld == "yuk" else 10.0}]
    recs.append({"kind": "summary", "windows": float(windows), "invalid_windows": float(invalid), "backend": backend or be,
                 "error": None, "queue_overflow": 0, "window_resets": 0, "hop_ms": 85.333, "deadline_misses": float(misses),
                 "win_p50_ms": 2.0, "win_p99_ms": p99, "win_max_ms": p99 + 1, "e2e_p99_ms": 40.0, "e2e_max_ms": 50.0,
                 "infer_p99_ms": 2.5, "queue_depth_max": 30.0,
                 "sensor_stats": {"fifo_resets": fifo_resets, "read_errors": 0, "dropped": 0}, "rt": blk})
    (folder / f"{cell}.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    if ld == "yuk" and load:
        (folder / f"{cell}_yuk.json").write_text(json.dumps({"procs": 3, "cpus_requested": [0, 1, 2], "pinned": True,
                                                              "elapsed_s": 135.0}))


def _full(folder: Path, **over):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "matris.json").write_text(json.dumps(MX))
    for cell in rs.ORDER:
        _cell(folder, cell, **over.get(cell, {}))
    return folder


def test_score_pass(tmp_path):
    d = _full(tmp_path / "ok")
    assert rs.main([str(d)]) == 0
    k = json.loads((d / "karar.json").read_text())
    assert k["karar"] == "GEÇTİ" and k["kart_olcumu"] and k["gecerli_karar"] and k["kaynak"] == "kart"
    assert all(c["gecerli"] for c in k["hucreler"].values())
    assert set(k["kurallar"]["tidl"]) == {"R1", "R2", "R3", "R4"}
    assert "Karar: GEÇTİ" in (d / "OZET.md").read_text()


@pytest.mark.parametrize("cell,over,failed", [
    ("yuk_tidl_rt", {"fifo_resets": 1}, "tidl:R1"),
    ("yuk_cpu_rt", {"invalid": 3, "gaps": 3}, "cpu:R2"),
    ("yuk_tidl_rt", {"p99": 43.0}, "tidl:R3"),
    ("yuk_cpu_rt", {"misses": 1}, "cpu:R3"),
    ("yuk_tidl_rt", {"p99": 4.5}, "tidl:R4"),        # default p99 3.0 -> limit 4.0
])
def test_score_fail_cases(tmp_path, cell, over, failed):
    d = _full(tmp_path / "f", **{cell: over})
    assert rs.main([str(d)]) == 1
    k = json.loads((d / "karar.json").read_text())
    assert k["karar"] == "KALDI" and failed in k["kalan_kurallar"]


def test_score_r4_tolerance_is_relative_for_large_p99(tmp_path):
    d = _full(tmp_path / "t", yuk_cpu_varsayilan={"p99": 20.0}, yuk_cpu_rt={"p99": 21.9})  # limit 22.0
    assert rs.main([str(d)]) == 0


def test_score_default_under_load_is_information_only(tmp_path):
    d = _full(tmp_path / "i", yuk_tidl_varsayilan={"fifo_resets": 2, "invalid": 5, "gaps": 5})
    assert rs.main([str(d)]) == 0
    k = json.loads((d / "karar.json").read_text())
    assert k["bilgi"]["yuk_tidl_varsayilan_R1_R3"] == {"R1": False, "R2": False, "R3": True}


@pytest.mark.parametrize("cell,over,why", [
    ("yuk_tidl_rt", {"backend": "cpu"}, "G3"),
    ("yuk_tidl_rt", {"windows": 1265}, "G4"),
    ("yuk_cpu_rt", {"rt_block": {**_rt_block("rt"), "rt_priority": {"requested": 50, "applied": False,
                                                                     "error": "permission denied"}}}, "G5"),
    ("yuk_cpu_varsayilan", {"load": False}, "G6"),
    ("yuk_tidl_varsayilan", {"source": "icm20948-spi+inject"}, "G2"),
])
def test_score_invalid_cell_gives_incomplete(tmp_path, cell, over, why):
    d = _full(tmp_path / "e", **{cell: over})
    assert rs.main([str(d)]) == 3
    k = json.loads((d / "karar.json").read_text())
    assert k["karar"] == "EKSİK" and cell in k["eksik_hucreler"]
    assert any(w.startswith(why) for w in k["hucreler"][cell]["gecersizlik"])


def test_score_rt_must_reach_every_running_thread(tmp_path):
    blk = _rt_block("rt")
    blk["cpu_affinity"] = {**blk["cpu_affinity"], "other_threads_applied": 1}
    d = _full(tmp_path / "th", yuk_tidl_rt={"rt_block": blk})
    assert rs.main([str(d)]) == 3
    k = json.loads((d / "karar.json").read_text())
    assert any(w.startswith("G5: sabitleme çalışan tüm") for w in k["hucreler"]["yuk_tidl_rt"]["gecersizlik"])
    blk["cpu_affinity"] = {**blk["cpu_affinity"], "other_threads": None, "other_threads_applied": None}
    d = _full(tmp_path / "th2", yuk_tidl_rt={"rt_block": blk})
    assert rs.main([str(d)]) == 3  # thread coverage unknown: cannot be scored


@pytest.mark.parametrize("drop", ["sensor_stats", "queue_overflow", "win_p99_ms", "deadline_misses",
                                  "invalid_windows", "hop_ms", "fifo_resets"])
def test_score_missing_numbers_are_incomplete_not_fail(tmp_path, drop):
    d = _full(tmp_path / "n")
    p = d / "yuk_cpu_rt.jsonl"
    recs = [json.loads(x) for x in p.read_text().splitlines()]
    for r in recs:
        if r["kind"] == "summary":
            if drop == "fifo_resets":
                r["sensor_stats"].pop("fifo_resets")
            else:
                r.pop(drop)
        if r["kind"] == "rt_settings" and drop == "hop_ms":
            r.pop("hop_ms")
    p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    assert rs.main([str(d)]) == 3
    k = json.loads((d / "karar.json").read_text())
    assert k["karar"] == "EKSİK" and not k["kalan_kurallar"]
    assert any(w.startswith("G1: sayı olmayan") for w in k["hucreler"]["yuk_cpu_rt"]["gecersizlik"])


def test_score_missing_cell_and_failure_gives_fail(tmp_path):
    d = _full(tmp_path / "m", yuk_cpu_rt={"fifo_resets": 1})
    (d / "yuk_tidl_rt.jsonl").unlink()
    assert rs.main([str(d)]) == 1  # a failed rule wins over a missing cell


def test_score_simulated_is_never_a_board_result(tmp_path):
    d = _full(tmp_path / "s", **{c: {"source": "dryrun-sim:icm20948-spi", "board": None} for c in rs.ORDER})
    assert rs.main([str(d)]) == 3  # without --allow-sim simulated cells are invalid
    assert rs.main([str(d), "--allow-sim"]) == 0
    k = json.loads((d / "karar.json").read_text())
    assert k["kaynak"] == "simülasyon" and k["kart_olcumu"] is False and k["gecerli_karar"] is False
    assert "SİMÜLASYON" in (d / "OZET.md").read_text()


def test_score_short_rehearsal_is_not_a_valid_decision(tmp_path):
    d = _full(tmp_path / "q")
    (d / "matris.json").write_text(json.dumps({**MX, "sure_s": 20.0}))
    assert rs.main([str(d)]) == 0
    k = json.loads((d / "karar.json").read_text())
    assert k["on_kayitli_ayarlar"] is False and k["gecerli_karar"] is False


def test_score_reads_gzip_and_rejects_missing_matrix(tmp_path):
    import gzip

    d = _full(tmp_path / "g")
    for p in d.glob("*.jsonl"):
        p.with_suffix(".jsonl.gz").write_bytes(gzip.compress(p.read_bytes()))
        p.unlink()
    assert rs.main([str(d)]) == 0
    (d / "matris.json").unlink()
    assert rs.main([str(d)]) == 2


# ------------------------------------------------------------------------------------------- shell helpers
NEW_SH = ["board_rt_load_check.sh", "board_pending.sh", "wait_board_done.sh"]


@pytest.mark.parametrize("name", NEW_SH)
def test_scripts_parse_and_have_help(name):
    assert subprocess.run(["bash", "-n", str(SCRIPTS / name)]).returncode == 0
    r = subprocess.run(["bash", str(SCRIPTS / name), "--help"], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and r.stdout.strip()


@pytest.mark.parametrize("name", NEW_SH)
def test_scripts_never_reboot_install_or_change_system_settings(name):
    code = "\n".join(x for x in (SCRIPTS / name).read_text().splitlines() if not x.lstrip().startswith("#"))
    for bad in ("reboot", "apt-get", "apt install", "pip install", "sysctl -w", "> /proc/sys", "pgrep"):
        assert bad not in code, (name, bad)


def test_rt_load_check_rejects_bad_arguments():
    for argv in (["--seconds", "x"], ["--seconds", "1000"], ["--nope"]):
        r = subprocess.run(["bash", str(SCRIPTS / "board_rt_load_check.sh"), *argv], capture_output=True, text=True,
                           timeout=30)
        assert r.returncode == 2


def test_rt_load_check_needs_root_on_the_board(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("running as root")
    env = {**os.environ, "TINY_AERO_BOARD_OUT": str(tmp_path), "PY": sys.executable}
    r = subprocess.run(["bash", str(SCRIPTS / "board_rt_load_check.sh"), "--seconds", "5"], capture_output=True,
                       text=True, env=env, timeout=60)
    assert r.returncode == 3 and "root" in (r.stdout + r.stderr)
    assert not list(tmp_path.rglob("*.jsonl"))  # nothing measured


def _fake_scripts(d: Path, codes: dict) -> Path:
    d.mkdir()
    for name, code in codes.items():
        out = d / f"out_{name}"
        (d / name).write_text(f"#!/usr/bin/env bash\nmkdir -p '{out}'\necho \"# {name} ozet\" > '{out}/OZET.md'\n"
                              f"echo \"args: $*\"\necho \"çıktılar: {out}\"\nexit {code}\n")
    return d


def _pending_env(tmp_path, sd):
    return {**os.environ, "TINY_AERO_PENDING_SCRIPT_DIR": str(sd), "TINY_AERO_BOARD_OUT": str(tmp_path / "bo"),
            "TINY_AERO_PENDING_PIDFILE": str(tmp_path / "p.pid"), "TINY_AERO_PENDING_DONE": str(tmp_path / "p.done"),
            "TINY_AERO_PENDING_LOG": str(tmp_path / "p.log")}


def test_board_pending_runs_all_continues_on_failure_and_writes_marker(tmp_path):
    sd = _fake_scripts(tmp_path / "sd", {"board_chain_v2_check.sh": 0, "board_sensor_fault_check.sh": 1,
                                         "board_consistency_check.sh": 0, "board_rt_load_check.sh": 3})
    r = subprocess.run(["bash", str(SCRIPTS / "board_pending.sh"), "--dry-run", "--include-chain-v2",
                        "--skip-consistency"],
                       capture_output=True, text=True, env=_pending_env(tmp_path, sd), timeout=60)
    assert r.returncode == 0, r.stderr
    done = (tmp_path / "p.done").read_text()
    assert "durum: tamam" in done and "chain_v2=0" in done and "sensor_fault=1" in done
    assert "consistency=atlandi" in done and "rt_load=3" in done and "hata_sayisi=2" in done
    assert not (tmp_path / "p.pid").exists()
    ozet = (tmp_path / "bo" / "bekleyen" / "OZET.md").read_text()
    assert "KURU ÇALIŞTIRMA" in ozet and "| sensor_fault | ADR-0029 | 1 |" in ozet and "## board_rt_load_check.sh ozet" in ozet
    assert "args: --dry-run" in (tmp_path / "bo" / "bekleyen" / "rt_load_konsol.txt").read_text()


def test_board_pending_skips_chain_v2_by_default_and_refuses_it_on_the_board(tmp_path):
    """ADR-0027 ran on the board on 2026-12-16 and did not pass; its single-trial rule forbids a rerun. The runner
    skips chain_v2 by default, and --include-chain-v2 is accepted only for a dry run."""
    sd = _fake_scripts(tmp_path / "sd", {n: 0 for n in ("board_chain_v2_check.sh", "board_sensor_fault_check.sh",
                                                        "board_consistency_check.sh", "board_rt_load_check.sh")})
    env = _pending_env(tmp_path, sd)
    r = subprocess.run(["bash", str(SCRIPTS / "board_pending.sh"), "--include-chain-v2", "--randevu-2saat"],
                       capture_output=True, text=True, env=env, timeout=30)
    assert r.returncode == 2 and "ADR-0027" in r.stderr and "--dry-run" in r.stderr
    assert not (tmp_path / "p.done").exists() and not (tmp_path / "p.pid").exists()
    assert not (sd / "out_board_chain_v2_check.sh").exists()
    # default board run: three remaining steps (~35 min) start without the long-slot flag; chain_v2 is skipped
    r = subprocess.run(["bash", str(SCRIPTS / "board_pending.sh")], capture_output=True, text=True, env=env,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    done = (tmp_path / "p.done").read_text()
    assert "durum: tamam" in done and "chain_v2=atlandi" in done and "sensor_fault=0" in done
    assert "consistency=0" in done and "rt_load=0" in done and "hata_sayisi=0" in done
    assert not (sd / "out_board_chain_v2_check.sh").exists()
    # the old flag stays accepted and changes nothing
    r = subprocess.run(["bash", str(SCRIPTS / "board_pending.sh"), "--randevu-2saat", "--skip-chain-v2"],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "chain_v2=atlandi" in (tmp_path / "p.done").read_text()
    assert not (sd / "out_board_chain_v2_check.sh").exists()


def test_board_pending_stops_the_running_step_at_once(tmp_path):
    """TERM to the pending runner reaches the running step (and its children) right away; the step's own cleanup
    runs and the marker says "kesildi". Before, bash ran the trap only after the foreground step ended."""
    sd = tmp_path / "sd"
    sd.mkdir()
    flag = tmp_path / "cleanup_ran"
    child_pid = tmp_path / "child.pid"
    (sd / "board_chain_v2_check.sh").write_text(
        "#!/usr/bin/env bash\n"
        f"trap 'echo temizlik > \"{flag}\"' EXIT\ntrap 'exit 130' INT TERM\n"
        f"sleep 60 & echo $! > \"{child_pid}\"\nwait\n")
    for n in ("board_sensor_fault_check.sh", "board_consistency_check.sh", "board_rt_load_check.sh"):
        (sd / n).write_text("#!/usr/bin/env bash\nexit 0\n")
    p = subprocess.Popen(["bash", str(SCRIPTS / "board_pending.sh"), "--dry-run", "--include-chain-v2"],
                         env=_pending_env(tmp_path, sd),
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        assert _wait_file(child_pid, timeout=20)
        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=20) == 130
        assert time.monotonic() - t0 < 15
    finally:
        if p.poll() is None:
            p.kill()
    assert flag.is_file()
    assert not _alive(int(child_pid.read_text()))
    done = (tmp_path / "p.done").read_text()
    assert "durum: kesildi" in done and "sensor_fault=calismadi" in done


def test_board_pending_refuses_a_second_run(tmp_path):
    sd = _fake_scripts(tmp_path / "sd", {})
    (tmp_path / "p.pid").write_text(f"{os.getpid()}\n")  # this test process is alive
    r = subprocess.run(["bash", str(SCRIPTS / "board_pending.sh"), "--dry-run"], capture_output=True, text=True,
                       env=_pending_env(tmp_path, sd), timeout=30)
    assert r.returncode == 4 and not (tmp_path / "p.done").exists()


def _fake_ssh(tmp_path) -> Path:
    p = tmp_path / "fake_ssh"
    p.write_text('#!/usr/bin/env bash\nfor last; do :; done\nexec bash -c "$last"\n')  # runs the remote command locally
    p.chmod(0o755)
    return p


def _wait(tmp_path, *extra, timeout=30):
    env = {**os.environ, "TINY_AERO_SSH": str(_fake_ssh(tmp_path))}
    return subprocess.run(["bash", str(SCRIPTS / "wait_board_done.sh"), "kart", "--interval", "1",
                           "--done", str(tmp_path / "x.done"), "--pidfile", str(tmp_path / "x.pid"), *extra],
                          capture_output=True, text=True, env=env, timeout=timeout)


def test_wait_board_done_success_and_failure(tmp_path):
    (tmp_path / "x.done").write_text("bitti: t\ndurum: tamam\nchain_v2=0\nhata_sayisi=0\n")
    r = _wait(tmp_path)
    assert r.returncode == 0 and "chain_v2=0" in r.stdout
    (tmp_path / "x.done").write_text("bitti: t\ndurum: tamam\nchain_v2=1\nhata_sayisi=1\n")
    assert _wait(tmp_path).returncode == 1


def test_wait_board_done_polls_running_then_times_out(tmp_path):
    (tmp_path / "x.pid").write_text(f"{os.getpid()}\n")
    r = _wait(tmp_path, "--timeout", "1")
    assert r.returncode == 3 and "çalışıyor" in r.stdout


def test_wait_board_done_reports_vanished_process(tmp_path):
    r = _wait(tmp_path, "--timeout", "60")
    assert r.returncode == 4


def test_wait_board_done_needs_host():
    r = subprocess.run(["bash", str(SCRIPTS / "wait_board_done.sh")], capture_output=True, text=True, timeout=10)
    assert r.returncode == 2
