"""ADR-0034: hardware FIFO as the default IMU read mode of the live path; board acceptance scorer and script.

The board acceptance protocol gave KALDI on 2026-12-18 (benchmarks/o1_2026-12-18/), so the default went back to
"poll" as pre-registered; "fifo" stays available. The scorer / script tests below are unchanged."""

from __future__ import annotations

import gzip
import json
import signal
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import fifo_default_score as fs  # noqa: E402
from tiny_aero import cli  # noqa: E402


@pytest.fixture
def restore_signals():
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    yield
    for s, h in old.items():
        signal.signal(s, h)


# ------------------------------------------------------------------------------------------------ CLI default
def test_default_read_mode_is_poll_after_kaldi(monkeypatch):
    """ADR-0034 KALDI (2026-12-18): the default is poll again; fifo stays available by flag and environment."""
    monkeypatch.delenv(cli.IMU_READ_MODE_ENV, raising=False)
    monkeypatch.delenv(cli.SENSOR_CHAIN_ENV, raising=False)
    assert cli.DEFAULT_IMU_READ_MODE == "poll"
    assert cli.imu_read_mode(types.SimpleNamespace()) == "poll"
    assert cli.imu_read_mode(types.SimpleNamespace(imu_read_mode=None)) == "poll"
    # fifo stays available: flag and environment variable
    assert cli.imu_read_mode(types.SimpleNamespace(imu_read_mode="fifo")) == "fifo"
    monkeypatch.setenv(cli.IMU_READ_MODE_ENV, "fifo")
    assert cli.imu_read_mode(types.SimpleNamespace()) == "fifo"


@pytest.mark.parametrize("cmd", (["live"], ["learn"], ["record", "--out", "x.csv"]))
def test_parsers_leave_the_default_to_imu_read_mode(cmd):
    ap = cli.build_parser()
    assert ap.parse_args(cmd).imu_read_mode is None  # None -> env -> poll
    assert ap.parse_args([*cmd, "--imu-read-mode", "fifo"]).imu_read_mode == "fifo"


def test_service_default_is_poll_after_kaldi():
    from tiny_aero.service import DEFAULTS, load_config

    assert DEFAULTS["imu_read_mode"] == "poll" and load_config(None)["imu_read_mode"] == "poll"


def test_sensor_read_settings(monkeypatch):
    monkeypatch.delenv(cli.IMU_READ_MODE_ENV, raising=False)
    monkeypatch.delenv(cli.SENSOR_CHAIN_ENV, raising=False)
    assert cli.sensor_read_settings(types.SimpleNamespace()) == {"imu_read_mode": "poll", "sensor_chain": "dlpf"}
    assert cli.sensor_read_settings(types.SimpleNamespace(imu_read_mode="fifo")) == {
        "imu_read_mode": "fifo", "sensor_chain": "dlpf"}
    # the software chains read the FIFO whatever was asked for
    assert cli.sensor_read_settings(types.SimpleNamespace(imu_read_mode="poll", sensor_chain="ardupilot-375")) == {
        "imu_read_mode": "fifo", "sensor_chain": "ardupilot-375"}


def test_evaluate_parser_has_no_read_mode():
    """The jury path reads no sensor: evaluate has no read-mode option."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["evaluate", "--imu-read-mode", "fifo"])


@pytest.mark.parametrize("extra,want", (([], "poll"), (["--imu-read-mode", "fifo"], "fifo")))
def test_live_dry_run_identity_records_the_read_mode(monkeypatch, tmp_path, restore_signals, extra, want):
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("TINY_AERO_DRY_RUN", "1")
    monkeypatch.delenv(cli.IMU_READ_MODE_ENV, raising=False)
    monkeypatch.delenv(cli.SENSOR_CHAIN_ENV, raising=False)
    log = tmp_path / "live.jsonl"
    assert cli.main(["live", "--backend", "cpu", "--seconds", "1", "--quiet", "--log", str(log), *extra]) == 0
    recs = [json.loads(x) for x in log.read_text().splitlines()]
    ident = recs[0]
    assert ident["kind"] == "identity" and ident["imu_read_mode"] == want and ident["sensor_chain"] == "dlpf"
    assert recs[-1]["kind"] == "summary" and recs[-1]["error"] is None


# ------------------------------------------------------------------------------------------------ scorer
REAL = "icm20948-spi"


def _write(path: Path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def _make(folder: Path, a_karar="GEÇTİ", a_mode="fifo", source=REAL, b_mode="fifo", windows=21000, invalid=0,
          elapsed=1800.5, error=None, events=(), device=(), baseline=True, summary=True, a=True, board="O1"):
    if a:
        d = folder / "sensor_ariza"
        d.mkdir(parents=True, exist_ok=True)
        (d / "karar.json").write_text(json.dumps({"karar": a_karar, "K1": {"donma": {"gecti": True}},
                                                  "K3": {"once": {"gecti": True, "alarmlar": {}}}}))
        _write(d / "ariza.jsonl.gz", [{"kind": "identity", "source": source + "+inject", "imu_read_mode": a_mode,
                                       "sensor_chain": "dlpf", "board_model": board}])
    recs = [{"kind": "identity", "source": source, "imu_read_mode": b_mode, "sensor_chain": "dlpf",
             "board_model": board, "backend": "tidl"}]
    recs += [{"kind": "window", "valid": False, "issues": ["timestamp_gap"]}] * min(int(invalid), 5)
    recs.append({"kind": "health", "device_baseline": {"feature_kind": "bands"} if baseline else None})
    recs += [{"kind": "event", "state": s} for s in events]
    recs += [{"kind": "device", "state": s} for s in device]
    if summary:
        recs.append({"kind": "summary", "samples": 675000.0, "windows": float(windows),
                     "invalid_windows": float(invalid), "elapsed_s": elapsed, "error": error, "window_resets": 0,
                     "infer_p99_ms": 2.3, "e2e_p99_ms": 24.0,
                     "sensor_stats": {"fifo_resets": 3, "rate_faults": 0, "read_errors": 0, "dropped": 40}})
    _write(folder / "dinlenme" / "izle.jsonl.gz", recs)
    return folder


def test_score_pass(tmp_path):
    k = fs.score(_make(tmp_path))
    assert k["karar"] == "GEÇTİ" and k["kart_olcumu"] is True
    b = k["B_dinlenme_ogren_izle"]
    assert b["karar"] == "GEÇTİ" and set(b["kurallar"]) == {"D1", "D2", "D3"}
    assert abs(b["rapor"]["fifo_sifirlama_100s"] - 100 * 3 / 1800.5) < 1e-9  # reported, not judged
    assert fs.main([str(tmp_path)]) == 0 and (tmp_path / "OZET.md").is_file()
    assert "Karar: GEÇTİ" in (tmp_path / "OZET.md").read_text()


@pytest.mark.parametrize("kw,rule", [
    (dict(invalid=106), "D2"),                      # 106 / 21000 = 0.50476 % > 0.5 %
    (dict(events=("NORMAL", "SUSPECTED_ANOMALY")), "D3"),
    (dict(events=("ANOMALY",)), "D3"),
    (dict(device=("DEVICE_ANOMALY",)), "D3"),
    (dict(error="SensorError: FIFO rate fault", elapsed=300.0), "D1"),  # a sensor error is a failure, not a gap
])
def test_score_fail(tmp_path, kw, rule):
    k = fs.score(_make(tmp_path, **kw))
    b = k["B_dinlenme_ogren_izle"]
    assert k["karar"] == "KALDI" and b["karar"] == "KALDI" and b["kurallar"][rule]["gecti"] is False
    assert fs.main([str(tmp_path)]) == 1


def test_score_invalid_share_boundary_passes(tmp_path):
    assert fs.score(_make(tmp_path, invalid=105))["karar"] == "GEÇTİ"  # 105 / 21000 = 0.5 % exactly


def test_sensor_invalid_events_are_reported_not_judged(tmp_path):
    k = fs.score(_make(tmp_path, events=("SENSOR_INVALID", "NORMAL", "SENSOR_INVALID")))
    assert k["karar"] == "GEÇTİ" and k["B_dinlenme_ogren_izle"]["rapor"]["sensor_invalid_olayi"] == 2


@pytest.mark.parametrize("kw", [
    dict(b_mode="poll"), dict(b_mode=None), dict(baseline=False), dict(summary=False), dict(elapsed=1700.0),
    dict(source="dryrun-sim:" + REAL), dict(source=REAL + "+selftest"),
])
def test_score_b_incomplete(tmp_path, kw):
    k = fs.score(_make(tmp_path, **kw))
    assert k["B_dinlenme_ogren_izle"]["karar"] == "EKSİK" and k["karar"] == "EKSİK"
    assert fs.main([str(tmp_path)]) == 3


@pytest.mark.parametrize("kw", [dict(a=False), dict(a_mode="poll"), dict(a_karar="?")])
def test_score_a_incomplete(tmp_path, kw):
    k = fs.score(_make(tmp_path, **kw))
    assert k["A_adr0029_fifo"]["karar"] == "EKSİK" and k["karar"] == "EKSİK"


def test_adr0029_kaldi_on_fifo_fails_the_protocol(tmp_path):
    k = fs.score(_make(tmp_path, a_karar="KALDI"))
    assert k["A_adr0029_fifo"]["karar"] == "KALDI" and k["karar"] == "KALDI"


def test_failure_beats_incomplete(tmp_path):
    assert fs.score(_make(tmp_path, a=False, invalid=500))["karar"] == "KALDI"


def test_simulated_needs_allow_sim_and_is_never_a_board_result(tmp_path):
    _make(tmp_path, source="dryrun-sim:" + REAL, elapsed=60.2, board=None)
    assert fs.score(tmp_path)["karar"] == "EKSİK"
    k = fs.score(tmp_path, allow_sim=True, rest_s=60.0)
    assert k["karar"] == "GEÇTİ" and k["kart_olcumu"] is False and "SİMÜLASYON" in k["kaynak"]
    assert fs.main([str(tmp_path), "--allow-sim", "--rest-s", "60"]) == 0
    assert "O1 ölçümü DEĞİLDİR" in (tmp_path / "OZET.md").read_text()


def test_score_bad_arguments(tmp_path):
    assert fs.main([str(tmp_path / "yok")]) == 2
    assert fs.main([str(tmp_path), "--rest-s", "60"]) == 2  # the pre-registered 1800 s cannot be shortened on a board
    assert fs.main([str(tmp_path), "--allow-sim", "--rest-s", "0"]) == 2


def test_prereg_constants_match_the_adr():
    text = (ROOT / "docs" / "adr" / "0034-fifo-default-read-mode.md").read_text(encoding="utf-8")
    assert fs.PREREG_REST_S == 1800.0 and fs.MAX_INVALID_SHARE == 0.005 and fs.MIN_DURATION_SHARE == 0.98
    for s in ("--seconds 1800", "0,005", "0,98 × 1800 = 1764 s", "--seconds 60 --ignore-idle-gate",
              "SUSPECTED_ANOMALY", "DEVICE_ANOMALY", "K1–K4 değiştirilmeden"):
        assert s in text, s


# ------------------------------------------------------------------------------------------------ board script
BOARD = SCRIPTS / "board_fifo_default_check.sh"


def _sh(*args, **env):
    import os

    e = {**os.environ, **env}
    return subprocess.run(["bash", str(BOARD), *args], capture_output=True, text=True, env=e, timeout=60)


def test_board_script_plan_fits_the_slot():
    r = _sh("--plan")
    assert r.returncode == 0, r.stderr
    assert "1800 s" in r.stdout and "learn 60 s --ignore-idle-gate" in r.stdout
    assert "toplam tahmini ~42 dk" in r.stdout and "~52 dk" in r.stdout


@pytest.mark.parametrize("args", [("--rest-s", "60"), ("--skip-sensor-fault",), ("--bogus",), ("--dry-run", "--rest-s", "x")])
def test_board_script_refuses(args):
    assert _sh(*args).returncode == 2


def test_board_script_measures_the_default_path():
    text = BOARD.read_text(encoding="utf-8")
    assert "unset TINY_AERO_SENSOR_CHAIN TINY_AERO_IMU_READ_MODE" in text
    assert "--imu-read-mode" not in text.split("set -uo pipefail", 1)[1]  # never forces the mode itself
    assert "board_sensor_fault_check.sh" in text and "fifo_default_score.py" in text


def test_sensor_fault_script_accepts_and_records_the_read_mode():
    text = (SCRIPTS / "board_sensor_fault_check.sh").read_text(encoding="utf-8")
    assert 'echo "okuma kipi: $READ_MODE ($READ_MODE_FROM)"' in text and "Okuma kipi:" in text
    r = subprocess.run(["bash", str(SCRIPTS / "board_sensor_fault_check.sh"), "--imu-read-mode", "dma"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2


# ------------------------------------------------------------------------------------------------ review fixes
def test_truncated_gzip_log_is_incomplete_not_a_failure(tmp_path):
    _make(tmp_path)
    p = tmp_path / "dinlenme" / "izle.jsonl.gz"
    p.write_bytes(p.read_bytes()[:-12])  # cut the gzip trailer: EOFError on read
    k = fs.score(tmp_path)
    b = k["B_dinlenme_ogren_izle"]
    assert b["karar"] == "EKSİK" and any("okunamadı" in w for w in b["gecersizlik"])
    assert fs.main([str(tmp_path)]) == 3


def test_truncated_gzip_in_part_a_is_incomplete(tmp_path):
    _make(tmp_path)
    p = tmp_path / "sensor_ariza" / "ariza.jsonl.gz"
    p.write_bytes(p.read_bytes()[:-12])
    assert fs.score(tmp_path)["A_adr0029_fifo"]["karar"] == "EKSİK"
    assert fs.main([str(tmp_path)]) == 3


def test_non_object_log_lines_are_unreadable_not_a_crash(tmp_path):
    _make(tmp_path)
    p = tmp_path / "dinlenme" / "izle.jsonl.gz"
    lines = gzip.open(p, "rt").read().splitlines()
    _write(p, [])
    with gzip.open(p, "wt", encoding="utf-8") as f:
        f.write("42\n[1, 2]\n\"x\"\nnull\n" + "\n".join(lines) + "\n")
    k = fs.score(tmp_path)
    assert k["karar"] == "GEÇTİ" and k["B_dinlenme_ogren_izle"]["bozuk_satir"] == 4


@pytest.mark.parametrize("payload", ("[]", "[1, 2]", "42", "\"GEÇTİ\"", '{"karar": "GEÇTİ", "K1": [1], "K3": 5}'))
def test_part_a_karar_json_of_the_wrong_shape(tmp_path, payload):
    _make(tmp_path)
    (tmp_path / "sensor_ariza" / "karar.json").write_text(payload)
    k = fs.score(tmp_path)
    if payload.startswith("{"):
        assert k["A_adr0029_fifo"]["karar"] == "GEÇTİ"  # odd sub-fields are reported as empty, not crashed on
    else:
        assert k["A_adr0029_fifo"]["karar"] == "EKSİK"
    assert fs.main([str(tmp_path)]) in (0, 3)


def test_any_scorer_crash_exits_2_never_1(tmp_path, monkeypatch):
    _make(tmp_path)

    def boom(*_a, **_k):
        raise AttributeError("scorer bug")

    monkeypatch.setattr(fs, "score", boom)
    assert fs.main([str(tmp_path)]) == 2
    assert not (tmp_path / "karar.json").exists()


def test_real_board_run_with_part_a_missing_is_not_labelled_simulation(tmp_path):
    k = fs.score(_make(tmp_path, a=False))
    assert k["karar"] == "EKSİK" and k["kart_olcumu"] is False and k["simulasyon"] is False
    assert "SİMÜLASYON" not in k["kaynak"] and "kart" in k["kaynak"] and "A" in k["kaynak"]
    assert fs.main([str(tmp_path)]) == 3
    ozet = (tmp_path / "OZET.md").read_text()
    assert "DEĞİLDİR" not in ozet and "Kart koşusu, tam değil" in ozet


def test_dry_run_is_still_labelled_simulation(tmp_path):
    _make(tmp_path, source="dryrun-sim:" + REAL, elapsed=60.2, board=None, a=False)
    k = fs.score(tmp_path, allow_sim=True, rest_s=60.0)
    assert k["simulasyon"] is True and "SİMÜLASYON" in k["kaynak"]


@pytest.mark.parametrize("err,kind,sensor", [
    ("SensorError: FIFO rate fault", "SensorError", True),
    ("tiny_aero.sensors.base.SensorError: x", "SensorError", True),
    ("RuntimeError: TIDL subgraph failed", "RuntimeError", False),
    ("OSError: [Errno 28] No space left on device", "OSError", False),
])
def test_d1_reports_the_error_type(tmp_path, err, kind, sensor):
    k = fs.score(_make(tmp_path, error=err, elapsed=300.0))
    b = k["B_dinlenme_ogren_izle"]
    # pre-registered: any non-null summary.error is KALDI; the type is reported so the cause is visible
    assert b["karar"] == "KALDI" and b["kurallar"]["D1"]["hata_turu"] == kind
    assert b["kurallar"]["D1"]["sensor_hatasi"] is sensor and b["rapor"]["sensor_hatasi"] is sensor
    fs.main([str(tmp_path)])
    assert f"tür {kind}" in (tmp_path / "OZET.md").read_text()


def test_learn_step_sensor_error_is_reported(tmp_path):
    (tmp_path / "dinlenme").mkdir(parents=True)
    (tmp_path / "dinlenme" / "learn.txt").write_text(
        "Traceback (most recent call last):\n  ...\ntiny_aero.sensors.base.SensorError: FIFO rate fault\n")
    _make(tmp_path)
    (tmp_path / "dinlenme" / "izle.jsonl.gz").unlink()
    b = fs.score(tmp_path)["B_dinlenme_ogren_izle"]
    assert b["karar"] == "EKSİK"  # pre-registered: no baseline -> EKSİK; the cause is reported
    assert b["ogrenme"]["sensor_hatasi"] is True and "SensorError" in " ".join(b["gecersizlik"])


def test_board_script_rejects_a_verdict_code_without_karar_json():
    text = BOARD.read_text(encoding="utf-8")
    body = text.split("verdict() {", 1)[1].split("\n}\n", 1)[0]
    assert 'rm -f "$OUT/karar.json"' in body and "0|1|3)" in body and "*) SCORE_RC=2" in body


def test_board_script_verdict_guard_behaviour(tmp_path):
    """Run the verdict() function alone with a fake scorer: code 1 without karar.json becomes 2 (puanlanamadı)."""
    text = BOARD.read_text(encoding="utf-8")
    fn = "verdict() {" + text.split("verdict() {", 1)[1].split("\n}\n", 1)[0] + "\n}\n"
    fake = tmp_path / "scripts"
    fake.mkdir()
    for rc, write, want in ((1, False, 2), (1, True, 1), (0, True, 0), (3, True, 3), (139, False, 2), (0, "bad", 2)):
        out = tmp_path / f"o{rc}{write}"
        (out / "dinlenme").mkdir(parents=True)
        k = {0: "GEÇTİ", 1: "KALDI", 3: "EKSİK"}.get(rc, "?")
        body = ("import json,sys\n"
                + (f"open(sys.argv[1]+'/karar.json','w').write(json.dumps({{'karar': {k!r}}}))\n" if write is True
                   else "open(sys.argv[1]+'/karar.json','w').write('[]')\n" if write == "bad" else "")
                + f"sys.exit({rc})\n")
        (fake / "fifo_default_score.py").write_text(body)
        script = f'DRY=0; REST_S=1800; HERE="{tmp_path}"; OUT="{out}"\n{fn}verdict; echo "RC=$SCORE_RC"\n'
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
        assert f"RC={want}" in r.stdout, (rc, write, r.stdout, r.stderr)
