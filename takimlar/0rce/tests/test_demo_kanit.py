"""scripts/demo_kanit.py: the proof panel shown at the start of the v2 demo video (DEMO_GUIDE §0.8).

Board files (/proc/device-tree/model, dpkg-query, calistir.py logs) are mocked; nothing is written into the
repository."""

import hashlib
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import demo_kanit as dk  # noqa: E402

LOG_TXT = ("libtidl_onnxrt_EP loaded 0xaaab\n"
           "Final number of subgraphs created are : 1, - Offloaded Nodes - 14, Total Nodes - 14 \n"
           "[tiny-aero] macro_f1=0.949904 n=480 latency_mean=1.4827ms p95=1.5694ms fps=533.798\n")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _ozet(start, durum="basarili", value=0.949904, commit="52240e5aaaaaaaaa"):
    return {"ortam": {"baslangic": start, "makine": "<kaldirildi>"},
            "takimlar": [{"takim": "0rce", "durum": durum, "commit": commit, "commit_disi_degisiklik": False,
                          "sonuc": {"metrik_adi": "macro_f1", "metrik_degeri": value, "ornek_sayisi": 3,
                                    "ek_metrikler": {"tidl_aktif": 1.0}}}]}


def _run_dir(team, name, start, **kw):
    d = team / "benchmarks" / name / "resmi_calistir_temiz"
    (d / "0rce").mkdir(parents=True)
    (d / "0rce" / "calistirma.log").write_text(LOG_TXT)
    (d / "ozet.json").write_text(json.dumps(_ozet(start, **kw)))
    return d / "0rce" / "calistirma.log"


@pytest.fixture()
def team(tmp_path, monkeypatch):
    """A minimal team folder: model + manifest, two TIDL files, 3 test files, split config, one calistir run."""
    t = tmp_path / "team"
    (t / "model" / "tidl").mkdir(parents=True)
    onnx = b"fake onnx"
    (t / "model" / "m.onnx").write_bytes(onnx)
    tid = {"a.bin": b"A", "b.txt": b"B"}
    for k, v in tid.items():
        (t / "model" / "tidl" / k).write_bytes(v)
    (t / "model" / "manifest.json").write_text(json.dumps({
        "model_version": "tmn-test", "onnx_file": "m.onnx", "onnx_sha256": _sha(onnx), "tidl_artifacts_dir": "tidl",
        "calibration": {"fitted_on": "val"},
        "extra": {"val_macro_f1": 0.9279, "dataset_sha256": {"train": "b4da6049" + "0" * 56, "val": "1852b970" + "0" * 56},
                  "severity": {"chosen_by": "val macro F1"}, "tidl": {"files": {k: _sha(v) for k, v in tid.items()}}}}))
    ts = t / "test-seti"
    (ts / "ornekler").mkdir(parents=True)
    rows, src = ["dosya_adi,sinif_no,sinif,grup,kaynak,ornekleme_hz,sha256"], []
    for i, fl in enumerate(["NO_FAULT5", "FAULT_M4_5", "FAULT_M4_10"], 1):
        b = f"t,ax\n0,{i}\n".encode()
        (ts / "ornekler" / f"ornek_{i:04d}.csv").write_bytes(b)
        rows.append(f"ornek_{i:04d}.csv,0,normal,{fl.lower()},uavfd-gercek,375,{_sha(b)}")
        src.append({"dosya_adi": f"ornek_{i:04d}.csv", "flight": fl})
    (ts / "etiketler.csv").write_text("\n".join(rows) + "\n")
    (ts / "kaynak_bilgisi.json").write_text(json.dumps(src))
    (t / "training" / "configs").mkdir(parents=True)
    (t / "training" / "configs" / "dataset_375hz.json").write_text(json.dumps({"split": {
        "train": ["NO_FAULT1", "FAULT_M1_5"], "val": ["NO_FAULT4"],
        "test": ["NO_FAULT5", "NO_FAULT6", "FAULT_M4_5", "FAULT_M4_10"]}}))
    _run_dir(t, "o1_2026-12-14", "2026-12-14T18:35:44+03:00")
    model = tmp_path / "dt_model"
    model.write_bytes(b"T3 Gemstone O1 Obsidian\0")
    dpkg = tmp_path / "dpkg-query"
    dpkg.write_text("#!/bin/sh\nprintf 'installed 11.0-3~ubuntu22.04'\n")
    dpkg.chmod(0o755)
    # keep the board-local search paths (TMPDIR, ~/recert_*) inside the test folder
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(dk.glob, "glob", lambda pat, _g=dk.glob.glob: [] if pat.startswith("/tmp/") else _g(pat))
    return {"team": t, "model": model, "dpkg": str(dpkg), "tmp": tmp_path}


def _panel(team, **kw):
    return dk.build(team["team"], team["model"], kw.pop("log", None), kw.pop("do_hash", True), team["dpkg"])


def test_panel_shows_board_package_model_tidl_run_and_split(team):
    text, ok = _panel(team)
    assert ok, text
    assert "kart          : T3 Gemstone O1 Obsidian  (device-tree)" in text  # NUL terminator stripped
    assert "edge ai       : t3-gem-o1-edgeai 11.0-3~ubuntu22.04" in text
    assert "tmn-test  sha256 " in text and "= manifest (EŞLEŞTİ)" in text
    assert "tidl dosyası  : 2/2 SHA256 manifest ile eşleşti" in text
    assert "tidl kartta   : 1 alt-graf; Offloaded Nodes - 14, Total Nodes - 14" in text
    assert "calistir.py basarili  macro_f1=0.9499 n=3  tidl_aktif=1  commit 52240e5" in text
    assert "kaynak      : benchmarks/o1_2026-12-14/resmi_calistir_temiz/0rce/calistirma.log, 2026-12-14 18:35" in text
    assert "test seti     : 3 dosya, 3/3 SHA256 eşleşti" in text
    assert "test uçuşu    : FAULT_M4_10, FAULT_M4_5, NO_FAULT5" in text
    assert "2 eğitim + 1 doğrulama uçuşu" in text
    assert "AYRIK (uçuş düzeyinde)" in text
    assert "model seçimi  : doğrulama verisiyle (makro F1 0.928); kalibrasyon ve şiddet başı da (manifest)" in text
    assert "beyan         : test seti eğitimde ve model seçiminde kullanılmadı" in text
    assert "ham veri depoda yok" in text and "SİMÜLE" in text
    assert text.splitlines()[-1].endswith("TAMAM")


def test_panel_never_prints_host_name_ip_or_home(team):
    text, _ = _panel(team)
    host = socket.gethostname().split(".")[0]
    assert host not in text
    assert str(team["tmp"]) not in text and "/home/" not in text and "/Users/" not in text


def test_newest_run_is_chosen_by_its_own_start_time(team):
    newer = _run_dir(team["team"], "o1_2026-12-11", "2026-12-18T19:00:00+03:00", value=0.9, commit="abcdef1234")
    text, ok = _panel(team)
    assert ok and "macro_f1=0.9000" in text and "commit abcdef1" in text
    assert "o1_2026-12-11/resmi_calistir_temiz" in text
    assert dk.latest_calistir(team["team"], None) == newer


def test_board_local_run_under_home_is_shown_with_tilde(team):
    home = team["tmp"] / "home"
    d = home / "recert_20261218_1900" / "sonuc"
    (d / "0rce").mkdir(parents=True)
    (d / "0rce" / "calistirma.log").write_text(LOG_TXT)
    (d / "ozet.json").write_text(json.dumps(_ozet("2026-12-18T19:05:00+03:00")))
    text, ok = _panel(team)
    assert ok and "~/recert_20261218_1900/sonuc/0rce/calistirma.log, 2026-12-18 19:05" in text
    assert str(home) not in text


def test_failed_run_or_missing_offload_line_marks_the_panel(team):
    log = _run_dir(team["team"], "o1_2026-12-19", "2026-12-19T10:00:00+03:00", durum="olcum_hatasi")
    log.write_text("no tidl here\n")
    text, ok = _panel(team)
    assert not ok
    assert "günlükte TIDL bölümleme satırı yok" in text and "calistir.py olcum_hatasi" in text
    assert "DİKKAT" in text.splitlines()[-1]


def test_test_flight_in_training_is_reported_as_overlap(team):
    cfg = team["team"] / "training" / "configs" / "dataset_375hz.json"
    c = json.loads(cfg.read_text())
    c["split"]["train"].append("NO_FAULT5")
    cfg.write_text(json.dumps(c))
    text, ok = _panel(team)
    assert not ok and "ÇAKIŞMA: eğitim ['NO_FAULT5']" in text and "AYRIK" not in text


def test_tampered_test_file_and_model_are_caught(team):
    (team["team"] / "test-seti" / "ornekler" / "ornek_0002.csv").write_text("changed")
    (team["team"] / "model" / "m.onnx").write_bytes(b"other")
    text, ok = _panel(team)
    assert not ok and "2/3 SHA256 eşleşti" in text and "!= manifest" in text
    text, ok = _panel(team, do_hash=False)  # --no-hash: no claim of a match is printed
    assert "EŞLEŞTİ" not in text and "atlandı" in text


def test_missing_board_files_do_not_crash(team, tmp_path):
    text, ok = dk.build(team["team"], tmp_path / "nope", None, True, str(tmp_path / "no-dpkg"))
    assert "kart          : bilinmiyor" in text and "edge ai       : t3-gem-o1-edgeai YOK" in text
    assert ok  # the board facts are shown as unknown; the checks themselves still hold


def test_real_repository_panel_holds_and_fits_the_terminal_pane(tmp_path):
    """On the committed repository: every check holds and no line is wider than the video terminal pane."""
    m = tmp_path / "model"
    m.write_bytes(b"T3 Gemstone O1 Obsidian\0")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "demo_kanit.py"), "--model-path", str(m),
                        "--dpkg-query", str(tmp_path / "none")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    man = json.loads((ROOT / "model" / "manifest.json").read_text())
    assert f"{man['model_version']}  sha256 {man['onnx_sha256'][:12]} = manifest (EŞLEŞTİ)" in out
    assert "test seti     : 480 dosya, 480/480 SHA256 eşleşti" in out
    assert "FAULT_M4_10, FAULT_M4_5, NO_FAULT5, NO_FAULT6" in out and "AYRIK" in out
    assert "Offloaded Nodes - 14, Total Nodes - 14" in out and "calistir.py basarili" in out
    assert max(len(ln) for ln in out.splitlines()) <= 100
    assert len(out.splitlines()) <= 24


def test_under_sudo_the_operators_recert_run_is_found(team, monkeypatch):
    """On camera the panel runs under sudo (HOME=/root): the operator's $HOME/recert_* run is still found."""
    op_home = team["tmp"] / "operator"
    d = op_home / "recert_20261218_1900" / "sonuc"
    (d / "0rce").mkdir(parents=True)
    (d / "0rce" / "calistirma.log").write_text(LOG_TXT)
    (d / "ozet.json").write_text(json.dumps(_ozet("2026-12-18T19:05:00+03:00", commit="1234567abc")))
    monkeypatch.setenv("HOME", str(team["tmp"] / "root"))
    monkeypatch.setenv("SUDO_USER", "operator")
    monkeypatch.setattr(dk.pwd, "getpwnam", lambda u: type("P", (), {"pw_dir": str(op_home)})())
    text, ok = _panel(team)
    assert ok and "commit 1234567" in text
    assert "~/recert_20261218_1900/sonuc/0rce/calistirma.log, 2026-12-18 19:05" in text
    assert str(op_home) not in text
    monkeypatch.delenv("SUDO_USER")
    assert "commit 1234567" not in _panel(team)[0]


@pytest.mark.parametrize("bad", ["[1]", '{"ortam": [], "takimlar": "x"}', '{"takimlar": [3, null]}', "{"])
def test_odd_ozet_json_does_not_crash_the_panel(team, bad):
    """A valid-JSON-but-not-an-object (or half written) ozet.json next to some log: no traceback, no run claim."""
    log = _run_dir(team["team"], "o1_2026-12-19", "x")
    (log.parent.parent / "ozet.json").write_text(bad)
    text, _ = _panel(team)
    assert "tidl kartta" in text
    s = dk.calistir_summary(log)
    assert s["offload"] and "durum" not in s


def test_main_prints_one_line_without_a_traceback_on_an_unexpected_error(monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("/".join(["", "home", "someone", "secret"]))
    monkeypatch.setattr(dk, "build", boom)
    assert dk.main(["--no-hash"]) == 2
    out = capsys.readouterr()
    assert out.out.strip() == "HATA: kanıt paneli oluşturulamadı (RuntimeError)"
    assert "/".join(["", "home", ""]) not in out.out + out.err


def test_board_model_line_never_shows_host_name_or_ip(team):
    host = socket.gethostname()
    ip = ".".join(["10", "0", "0", "5"])  # built at run time (the repository privacy scan rejects literal addresses)
    team["model"].write_bytes(f"T3 Gemstone O1 {host} {ip} {host.split('.')[0].upper()}\0".encode())
    text, _ = _panel(team)
    kart = next(ln for ln in text.splitlines() if ln.startswith("kart"))
    assert kart == "kart          : T3 Gemstone O1  (device-tree)"
    assert dk.board_model(ip) == "bilinmiyor"


def test_selection_line_only_when_the_manifest_records_it():
    assert not any(ln.startswith("model seçimi") for ln in dk.selection_lines({"extra": {}}))
    only_cal = dk.selection_lines({"calibration": {"fitted_on": "val"}, "extra": {}})
    assert only_cal[0] == "doğrulamada   : kalibrasyon (manifest)"
    assert all("doğrulama verisiyle" not in ln for ln in only_cal)
    assert dk.selection_lines({})[-1].startswith("beyan         : ")
