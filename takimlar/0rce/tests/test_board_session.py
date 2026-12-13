"""scripts/board_session.sh (one-shot board booking runner) and scripts/tidl_perf.py (accelerator numbers).

Nothing here needs a board, root or the network: the official step clones a local fake repository whose
olcum/kontrol.py and olcum/calistir.py only write the files the real ones write; the soak runs as a dry run
(TINY_AERO_DRY_RUN=1: simulated IMU, CPU); tidl_perf runs CPU-only and must report TIDL as not measured.
All output goes to a temporary folder (TINY_AERO_BOARD_OUT)."""

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "board_session.sh"
sys.path.insert(0, str(ROOT / "scripts"))

import tidl_perf as tp  # noqa: E402

FAKE_KONTROL = """import sys
print("0rce: uygun")
"""
# writes what olcum/calistir.py writes (ozet.json/csv, <team>/durum.json, logs, cikti/sonuc.json); the log lines
# carry the output folder and the home folder so the test can check that both are scrubbed
FAKE_CALISTIR = r"""import argparse, json, os, subprocess
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--takim"); ap.add_argument("--cikti", type=Path)
a = ap.parse_args()
team = Path("takimlar") / a.takim
dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", "."], cwd=team,
                       capture_output=True, text=True).stdout
commit = subprocess.run(["git", "log", "-1", "--format=%H", "--", "."], cwd=team, capture_output=True,
                        text=True).stdout.strip()
d = a.cikti / a.takim
(d / "cikti").mkdir(parents=True)
(a.cikti / ".calisma").mkdir()
(a.cikti / ".calisma" / "junk.log").write_text("must not be archived")
sonuc = {"metrik_adi": "macro_f1", "metrik_degeri": 0.949951, "ek_metrikler": {"tidl_aktif": 0}}
(d / "cikti" / "sonuc.json").write_text(json.dumps(sonuc))
(d / "calistirma.log").write_text(f"output in {a.cikti}/x and home {os.environ['HOME']}/y\n")
(d / "kurulum.log").write_text("ok\n")
t = {"takim": a.takim, "durum": "basarili", "hata": None, "commit": commit,
     "commit_disi_degisiklik": bool(dirty), "sonuc": sonuc}
(d / "durum.json").write_text(json.dumps(t))
(a.cikti / "ozet.json").write_text(json.dumps({"ortam": {"makine": "x"}, "takimlar": [t]}))
(a.cikti / "ozet.csv").write_text("takim,durum\n0rce,basarili\n")
print("1 takım değerlendirilecek")
"""


def _git(cwd, *args):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "test",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "test"}
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=env).stdout


@pytest.fixture()
def fake_repo(tmp_path):
    repo = tmp_path / "origin"
    (repo / "olcum").mkdir(parents=True)
    (repo / "takimlar" / "0rce").mkdir(parents=True)
    (repo / "olcum" / "kontrol.py").write_text(FAKE_KONTROL)
    (repo / "olcum" / "calistir.py").write_text(FAKE_CALISTIR)
    (repo / "takimlar" / "0rce" / "README.md").write_text("x\n")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def _run(tmp_path, *args, timeout=240, **extra):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {"PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(home),
           "TMPDIR": str(tmp_path), "TINY_AERO_DRY_RUN": "1", "TINY_AERO_BOARD_OUT": str(tmp_path / "out"),
           "TINY_AERO_PYTHON": sys.executable, "TERM": "dumb"}
    env.update(extra)
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=env, timeout=timeout)


def test_board_session_parses_and_help_lists_flags(tmp_path):
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    r = _run(tmp_path, "--help")
    assert r.returncode == 0
    for flag in ("--skip-official", "--skip-soak", "--skip-perf", "--soak-seconds", "--keep-clone",
                 "remote_session.sh --setup", "TINY_AERO_DRY_RUN", "--imu-read-mode fifo"):
        assert flag in r.stdout
    assert not r.stdout.splitlines()[0].startswith("#")


@pytest.mark.parametrize("args", [("--bogus",), ("--soak-seconds", "x"), ("--soak-seconds", "0"),
                                  ("--branch", "a b"), ("--skip-official", "--skip-soak", "--skip-perf")])
def test_board_session_rejects_bad_arguments(tmp_path, args):
    r = _run(tmp_path, *args)
    assert r.returncode == 2, r.stdout + r.stderr


def test_board_session_needs_root_on_the_board(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("running as root")
    r = _run(tmp_path, "--skip-soak", "--skip-perf", TINY_AERO_DRY_RUN="0")
    assert r.returncode == 1 and "root" in r.stdout and not (tmp_path / "out").exists()


def test_board_session_never_reboots_or_installs():
    text = SCRIPT.read_text()
    body = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    for bad in ("reboot", "apt-get", "apt install", "pip install", "--apt-kur"):
        assert bad not in body.replace("systemctl reboot, yeniden", "")


def test_official_step_archives_a_clean_clone_run(tmp_path, fake_repo):
    r = _run(tmp_path, "--skip-soak", "--skip-perf", "--repo-url", f"file://{fake_repo}")
    assert r.returncode == 0, r.stdout + r.stderr
    dst = tmp_path / "out" / "resmi_calistir_temiz"
    for f in ("ozet.json", "ozet.csv", "kontrol.txt", "calistir_konsol.txt", "temiz_calistirma.json",
              "0rce/durum.json", "0rce/calistirma.log", "0rce/kurulum.log", "0rce/cikti/sonuc.json"):
        assert (dst / f).is_file(), f
    assert not list(dst.rglob("junk.log"))  # calistir.py's work copy is never archived
    t = json.loads((dst / "temiz_calistirma.json").read_text())
    head = _git(fake_repo, "rev-parse", "HEAD").strip()
    assert t["klon_commit"] == head == t["calistir_commit"]
    assert t["commit_disi_degisiklik"] is False and t["durum"] == "basarili" and t["temiz"] is True
    assert t["metrik_degeri"] == 0.949951
    log = (dst / "0rce" / "calistirma.log").read_text()
    assert "<cikti>/x" in log and "~/y" in log and str(tmp_path) not in log  # temp and home paths scrubbed
    assert "uygun" in (dst / "kontrol.txt").read_text()
    # the board host name recorded by calistir.py (ortam.makine) is never archived
    assert json.loads((dst / "ozet.json").read_text())["ortam"]["makine"] == "<kaldirildi>"
    assert "makine" not in (dst / "ozet.csv").read_text()
    # the clone (under the operator's home) and the calistir.py output are removed
    assert not list((tmp_path / "home").glob("tiny-aero-*"))
    assert not list(tmp_path.glob("tiny-aero-calistir.*"))  # calistir.py output lived in TMPDIR, removed too
    ozet = (tmp_path / "out" / "OZET.md").read_text()
    assert "KURU ÇALIŞTIRMA" in ozet and "basarili" in ozet and head in ozet and "| tamam |" in ozet


def test_official_step_failure_is_recorded_and_other_steps_still_run(tmp_path):
    r = _run(tmp_path, "--skip-soak", "--repo-url", f"file://{tmp_path}/nope",
             TINY_AERO_PERF_ARGS="--backends cpu --iterations 20 --warmup 2 --no-load --profile-runs 5")
    assert r.returncode == 1, r.stdout + r.stderr
    ozet = (tmp_path / "out" / "OZET.md").read_text()
    assert "HATA" in ozet and "hızlandırıcı ölçümü (tidl_perf.py) | tamam" in ozet
    assert (tmp_path / "out" / "tidl_perf" / "tidl_perf.json").is_file()


def test_soak_and_perf_dry_run_end_to_end(tmp_path):
    """FIFO soak (dry run: simulated chip in FIFO mode, CPU) + tidl_perf; numbers come only from the files."""
    pytest.importorskip("onnxruntime")
    r = _run(tmp_path, "--skip-official", "--soak-seconds", "4",
             TINY_AERO_PERF_ARGS="--iterations 30 --warmup 3 --load-procs 1 --profile-runs 10")
    assert r.returncode == 0, r.stdout + r.stderr
    out = tmp_path / "out"
    soak = out / "dayaniklilik_fifo"
    recs = [json.loads(x) for x in gzip.open(soak / "live_fifo.jsonl.gz", "rt") if x.strip()]
    assert any(x["kind"] == "window" for x in recs) and any(x["kind"] == "summary" for x in recs)
    k = json.loads((soak / "karsilastirma.json").read_text())
    assert k["kuru_calistirma"] is True and "DEĞİLDİR" in k["uyari"]
    assert k["fifo_okuma_modu_kullanildi"] is True
    assert "ham kayıtlardan" in k["yontem_notu"]  # recomputed columns may differ from the committed summary
    assert k["fifo"]["kaynak"].startswith("dryrun-sim:") and k["fifo"]["arka_uc"] == "cpu"
    assert k["fifo"]["pencere"] > 0 and k["fifo"]["etkin_ornekleme_hz"] > 0
    # the reference column is read from the committed 2026-12-11 poll-mode soak, not typed in
    ref = json.loads((ROOT / "benchmarks/o1_2026-12-11/dayaniklilik_15dk/ozet.json").read_text())
    assert k["poll_2026_12_11"]["gecersiz_pencere"] == ref["gecersiz_pencere"]
    assert k["poll_2026_12_11"]["etkin_ornekleme_hz"] == pytest.approx(ref["ozet"]["samples"] / ref["ozet"]["elapsed_s"])
    assert k["poll_2026_12_11"]["gecerli_pencerede_alarm_etiketi"] == 0  # README §9: no false alarm
    p = json.loads((out / "tidl_perf" / "tidl_perf.json").read_text())
    assert p["arka_uclar"]["tidl"]["durum"] == "atlandı" and p["o1_tidl_olcumu"] is False
    assert p["arka_uclar"]["cpu"]["durum"] == "olculdu"
    ozet = (out / "OZET.md").read_text()
    assert "KURU ÇALIŞTIRMA" in ozet and "FIFO" in ozet and "poll (2026-12-11)" in ozet and "CPU | boşta" in ozet
    assert "hesap yöntemi farkıdır" in ozet


def test_whole_output_folder_is_scrubbed_of_home_and_team_paths(tmp_path):
    """Output under the operator's home: tidl_perf console and every other archived text file name no
    absolute home or team-folder path (only the official step had its own scrub before)."""
    pytest.importorskip("onnxruntime")
    home = tmp_path / "home"
    out = home / "bench" / "o1_x"
    r = _run(tmp_path, "--skip-official", "--skip-soak", TINY_AERO_BOARD_OUT=str(out),
             TINY_AERO_PERF_ARGS="--backends cpu --iterations 10 --warmup 1 --no-load --profile-runs 3")
    assert r.returncode == 0, r.stdout + r.stderr
    texts = {f: f.read_text() for f in out.rglob("*") if f.is_file()}
    assert any(f.name == "konsol.txt" for f in texts) and "[tidl_perf] yazıldı: " in texts[out / "tidl_perf" / "konsol.txt"]
    for f, t in texts.items():
        assert str(home) not in t and str(ROOT) not in t, f
    assert not list(out.rglob("*.tmp"))


def test_scrub_replaces_home_and_team_paths_in_all_text_files(tmp_path):
    """The final whole-folder scrub (OPHOME -> '~', team folder -> '<takim>'), longest path first."""
    home = tmp_path / "home"
    team = home / "repo" / "takimlar" / "0rce"
    d = tmp_path / "out" / "x"
    d.mkdir(parents=True)
    (d / "a.json").write_text(json.dumps({"neden": f"artifacts at {team}/model/a.bin"}))
    (d / "b.txt").write_text(f"log {home}/z\n")
    (d / "c.bin").write_bytes(str(home).encode())
    py = SCRIPT.read_text().split("SCRUB_PY='", 1)[1].split("'\n", 1)[0]
    subprocess.run([sys.executable, "-c", py, str(tmp_path / "out"), str(team), "<takim>", str(home), "~"],
                   check=True)
    assert json.loads((d / "a.json").read_text())["neden"] == "artifacts at <takim>/model/a.bin"
    assert (d / "b.txt").read_text() == "log ~/z\n"
    assert (d / "c.bin").read_bytes() == str(home).encode()  # binary / unknown suffix untouched


# ------------------------------------------------------------------------------------------ tidl_perf
def test_latency_stats_and_jitter():
    s = tp.latency_stats([1_000_000] * 98 + [2_000_000, 10_000_000])
    assert s["n"] == 100 and s["p50_ms"] == pytest.approx(1.0) and s["max_ms"] == pytest.approx(10.0)
    assert s["jitter_p99_p50_ms"] == pytest.approx(s["p99_ms"] - s["p50_ms"]) and s["std_ms"] > 0
    assert tp.latency_stats([]) == {}


def test_profile_summary_splits_run_into_kernels_and_overhead():
    ev = []
    for _ in range(4):
        ev.append({"cat": "Session", "name": "model_run", "dur": 100})
        ev.append({"cat": "Node", "name": "TIDLExecutionProvider_TIDL_0_0_kernel_time", "dur": 70,
                   "args": {"provider": "TIDLExecutionProvider", "op_name": "TIDL_0"}})
        ev.append({"cat": "Node", "name": "Softmax_kernel_time", "dur": 10,
                   "args": {"provider": "CPUExecutionProvider", "op_name": "Softmax"}})
        ev.append({"cat": "Node", "name": "Softmax_fence_before", "dur": 5, "args": {}})
    s = tp.summarize_profile(ev)
    assert s["calistirma"] == 4 and s["model_run_ortalama_us"] == 100
    assert s["cekirdek_ortalama_us_saglayici_basina"] == {"TIDLExecutionProvider": 70, "CPUExecutionProvider": 10}
    assert s["orkestrasyon_ek_yuku_us"] == 20
    assert s["en_pahali_dugumler"][0]["node"] == "TIDLExecutionProvider_TIDL_0_0"
    assert tp.summarize_profile([])["durum"] == "veri yok"


def test_tidl_perf_cpu_only_reports_tidl_status_and_measures_cpu(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    monkeypatch.delenv("TINY_AERO_DRY_RUN", raising=False)
    out = tmp_path / "p.json"
    rc = tp.main(["--out", str(out), "--iterations", "40", "--warmup", "4", "--load-procs", "1",
                  "--profile-runs", "10"])
    d = json.loads(out.read_text())
    import onnxruntime as ort
    if "TIDLExecutionProvider" not in ort.get_available_providers():
        assert d["arka_uclar"]["tidl"]["durum"] == "yok" and "TIDLExecutionProvider" in d["arka_uclar"]["tidl"]["neden"]
        assert d["o1_tidl_olcumu"] is False and "DEĞİLDİR" in d["uyari"]
    assert rc == 0
    c = d["arka_uclar"]["cpu"]
    assert c["durum"] == "olculdu" and c["bosta"]["n"] == 40 and c["yuk_altinda"]["n"] == 40
    assert c["yuk"]["surec"] == 1 and c["yuk"]["biten_surec"] == 1 and c["yuk"]["dongu_sayilari"][0] > 0
    assert c["bosta"]["process_cpu_ms_per_run"] > 0
    assert c["ort_profili"]["durum"] == "olculdu" and c["ort_profili"]["calistirma"] == 10
    assert "CPUExecutionProvider" in c["ort_profili"]["cekirdek_ortalama_us_saglayici_basina"]
    assert d["toplu_dongu"]["durum"] == "atlandı" and "batch 1" in d["toplu_dongu"]["neden"]
    assert d["bos_graf_ek_yuku"]["durum"] in ("olculdu", "atlandı")
    assert d["model"]["surum"] and d["ortam"]["kuru_calistirma"] is False


def test_tidl_perf_dry_run_never_tries_tidl(tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    monkeypatch.setenv("TINY_AERO_DRY_RUN", "1")
    out = tmp_path / "p.json"
    assert tp.main(["--out", str(out), "--backends", "tidl", "--iterations", "5"]) == 1  # nothing measured
    d = json.loads(out.read_text())
    assert d["arka_uclar"]["tidl"]["durum"] == "atlandı" and "kuru" in d["arka_uclar"]["tidl"]["neden"]
    assert d["o1_tidl_olcumu"] is False


@pytest.mark.parametrize("argv", [["--backends", "gpu"], ["--iterations", "0"], ["--warmup", "-1"]])
def test_tidl_perf_rejects_bad_arguments(tmp_path, argv):
    assert tp.main(["--out", str(tmp_path / "p.json"), *argv]) == 2
    assert not (tmp_path / "p.json").exists()


def test_tidl_perf_writes_timings_before_profiling(tmp_path, monkeypatch):
    """A crash or hang in the profiling session (second in-process session) never loses the timings: the
    JSON on disk already holds them, marked incomplete."""
    pytest.importorskip("onnxruntime")
    monkeypatch.delenv("TINY_AERO_DRY_RUN", raising=False)
    out = tmp_path / "p.json"
    seen = {}

    def crash(*_a, **_k):
        seen.update(json.loads(out.read_text()))
        raise KeyboardInterrupt  # stands in for a crash that 'except Exception' would not catch

    monkeypatch.setattr(tp, "ort_profile", crash)
    with pytest.raises(KeyboardInterrupt):
        tp.main(["--out", str(out), "--backends", "cpu", "--iterations", "10", "--warmup", "1", "--no-load"])
    d = json.loads(out.read_text())
    assert d == seen and d["tamamlandi"] is False
    c = d["arka_uclar"]["cpu"]
    assert c["durum"] == "olculdu" and c["bosta"]["n"] == 10 and c["ort_profili"]["durum"] == "yarım"


def test_tidl_perf_final_file_is_complete_and_names_no_absolute_path(tmp_path, monkeypatch, capsys):
    pytest.importorskip("onnxruntime")
    monkeypatch.delenv("TINY_AERO_DRY_RUN", raising=False)
    out = tmp_path / "p.json"
    assert tp.main(["--out", str(out), "--backends", "cpu", "--iterations", "5", "--warmup", "1", "--no-load",
                    "--no-profile"]) == 0
    assert json.loads(out.read_text())["tamamlandi"] is True and not list(tmp_path.glob("*.tmp"))
    err = capsys.readouterr().err
    assert "[tidl_perf] yazıldı: p.json" in err and str(tmp_path) not in err
