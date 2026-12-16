"""ADR-0032: scripts/sonuc_karsilastir.py (official run <-> committed O1 reference, file by file).

Every input is a tmp_path copy of committed files (three archived O1 outputs, the ARM64 CPU reference, model/).
Nothing here reads test-seti/ or runs inference."""

from __future__ import annotations

import ast
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import sonuc_karsilastir as sk  # noqa: E402

O1_1211 = ROOT / "benchmarks/o1_2026-12-11/resmi_calistir/0rce/cikti"
O1_1211_R2 = ROOT / "benchmarks/o1_2026-12-11/oturum_olcumleri_r2/calistir/0rce/cikti"
O1_1214 = ROOT / "benchmarks/o1_2026-12-14/resmi_calistir_temiz/0rce/cikti"
CPU_CSV = ROOT / "benchmarks/dogrulama_2026-12-14/tahminler_final_test_arm64_cpu.csv"
CPU_SONUC = ROOT / "benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json"
CPU_META = ROOT / "benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_meta.json"
FILES = ("tahminler.csv", "sonuc.json", "sonuc_meta.json")


def _copy_run(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True)
    for f in FILES:
        shutil.copy(src / f, dst / f)
    return dst


def _cpu_run(dst: Path) -> Path:
    dst.mkdir(parents=True)
    shutil.copy(CPU_CSV, dst / "tahminler.csv")
    shutil.copy(CPU_SONUC, dst / "sonuc.json")
    shutil.copy(CPU_META, dst / "sonuc_meta.json")
    return dst


def _read_rows(p: Path) -> list:
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def _write_rows(p: Path, rows: list) -> None:
    with open(p, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def _edit(cikti: Path, name: str, col: str, value: str, fix_f1: bool) -> None:
    rows = _read_rows(cikti / "tahminler.csv")
    i = sk.HEADER.index(col)
    hit = [r for r in rows[1:] if r[0] == name]
    assert len(hit) == 1
    hit[0][i] = value
    _write_rows(cikti / "tahminler.csv", rows)
    if fix_f1:
        s = json.loads((cikti / "sonuc.json").read_text(encoding="utf-8"))
        s["metrik_degeri"] = sk.macro_f1(sk.read_predictions(cikti / "tahminler.csv"))
        (cikti / "sonuc.json").write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _cpu_answer(name: str) -> str:
    return next(r[2] for r in _read_rows(CPU_CSV)[1:] if r[0] == name)


def test_t1_o1_1211_is_identical(tmp_path):
    r = sk.karsilastir(_copy_run(O1_1211, tmp_path / "c"))
    assert r["karar"] == sk.AYNI and r["cikis_kodu"] == 0
    c = r["karsilastirma"]
    assert c["ayni_tahmin"] == 480 and c["en_buyuk_dguven"] == 0.0 and c["dF1"] == 0.0
    assert r["kontroller"]["K2_tutarlilik"]["f1_yeniden_hesap"] == 0.949904


def test_t2_o1_1211_r2_is_identical(tmp_path):
    assert sk.karsilastir(_copy_run(O1_1211_R2, tmp_path / "c"))["karar"] == sk.AYNI


def test_t3_cpu_fallback_is_expected_deviation(tmp_path):
    r = sk.karsilastir(_cpu_run(tmp_path / "c"))
    assert r["karar"] == sk.SAPMA_CPU and r["cikis_kodu"] == 1
    assert r["referans"]["tur"] == "cpu" and r["karsilastirma"]["ayni_tahmin"] == 480
    assert r["kontroller"]["K2_tutarlilik"]["f1_yeniden_hesap"] == 0.949951
    s = r["ikincil"]
    assert s["tur"] == "tidl" and s["farkli_tahmin_dosyalari"] == sorted(sk.SINIR_DOSYALARI)
    assert s["farkli_kume_8_sinir_dosyasi_mi"] is True and s["ayni_tahmin"] == 472


def test_t4_edited_row_without_score_is_inconsistent(tmp_path):
    c = _copy_run(O1_1214, tmp_path / "c")
    _edit(c, "ornek_0001.csv", "tahmin", "abnormal_vibration", fix_f1=False)
    r = sk.karsilastir(c)
    assert r["karar"] == sk.FARKLI and r["cikis_kodu"] == 2
    assert r["kontroller"]["K2_tutarlilik"]["gecti"] is False
    assert any(n.startswith("tutarsız çıktı") for n in r["nedenler"])


def test_t5_consistent_edit_outside_border_set_is_different(tmp_path):
    c = _copy_run(O1_1214, tmp_path / "c")
    _edit(c, "ornek_0001.csv", "tahmin", "abnormal_vibration", fix_f1=True)
    r = sk.karsilastir(c)
    assert r["kontroller"]["K2_tutarlilik"]["gecti"] is True
    assert r["karar"] == sk.FARKLI and r["cikis_kodu"] == 2
    diff = r["karsilastirma"]["farkli_tahmin"]
    assert [d["dosya"] for d in diff] == ["ornek_0001.csv"] and diff[0]["sinir_dosyasi"] is False
    assert any("sınır dosyası dışında" in n for n in r["nedenler"])


def test_t6_border_file_flip_is_small_tidl_deviation(tmp_path):
    c = _copy_run(O1_1214, tmp_path / "c")
    _edit(c, "ornek_0210.csv", "tahmin", _cpu_answer("ornek_0210.csv"), fix_f1=True)
    r = sk.karsilastir(c)
    assert r["karar"] == sk.SAPMA_TIDL and r["cikis_kodu"] == 1
    assert [d["dosya"] for d in r["karsilastirma"]["farkli_tahmin"]] == ["ornek_0210.csv"]


def test_t6b_confidence_only_change_is_small_tidl_deviation_not_identical(tmp_path):
    # ADR-0032 pre-registration note: the differing-prediction set may be empty (only confidence differs)
    c = _copy_run(O1_1214, tmp_path / "c")
    _edit(c, "ornek_0001.csv", "guven", "0.8512", fix_f1=False)
    r = sk.karsilastir(c)
    assert r["karar"] == sk.SAPMA_TIDL
    assert r["karsilastirma"]["en_buyuk_dguven"] == pytest.approx(0.0001)


def test_t7_changed_label_is_different_test_set(tmp_path):
    c = _copy_run(O1_1214, tmp_path / "c")
    _edit(c, "ornek_0001.csv", "gercek", "abnormal_vibration", fix_f1=True)
    r = sk.karsilastir(c)
    assert r["karar"] == sk.FARKLI and r["kontroller"]["K3_dosya"]["gecti"] is False
    assert r["karsilastirma"]["etiket_farki"] == ["ornek_0001.csv"]
    assert any(n.startswith("farklı test seti") for n in r["nedenler"])


def _model_copy(dst: Path, flip: str) -> Path:
    shutil.copytree(ROOT / "model", dst)
    p = dst / "tidl" / flip
    b = bytearray(p.read_bytes())
    b[len(b) // 2] ^= 0x01
    p.write_bytes(bytes(b))
    return dst


def test_t8_changed_tidl_artifact_is_different_and_named(tmp_path, capsys):
    model = _model_copy(tmp_path / "model", "subgraph_0_tidl_net.bin")
    r = sk.karsilastir(_copy_run(O1_1214, tmp_path / "c"), model)
    assert r["karar"] == sk.FARKLI and r["kontroller"]["K1_artefakt"]["gecti"] is False
    bad = [a["dosya"] for a in r["kontroller"]["K1_artefakt"]["satirlar"] if not a["eslesiyor"]]
    assert len(bad) == 1 and bad[0].endswith("tidl/subgraph_0_tidl_net.bin")
    sk.yazdir(r)
    line = [ln for ln in capsys.readouterr().out.splitlines() if "subgraph_0_tidl_net.bin" in ln]
    assert any(ln.rstrip().endswith(" farklı") for ln in line)


def test_t8b_tidl_artifact_does_not_decide_cpu_run(tmp_path):
    model = _model_copy(tmp_path / "model", "subgraph_0_tidl_net.bin")
    r = sk.karsilastir(_cpu_run(tmp_path / "c"), model)
    assert r["karar"] == sk.SAPMA_CPU
    assert any("TIDL dosyaları farklı" in u for u in r["uyarilar"])


def test_t8c_changed_onnx_decides_cpu_run(tmp_path):
    model = tmp_path / "model"
    shutil.copytree(ROOT / "model", model)
    with open(model / "tinymotionnet.onnx", "ab") as f:
        f.write(b"\0")
    assert sk.karsilastir(_cpu_run(tmp_path / "c"), model)["karar"] == sk.FARKLI


def test_t9_missing_meta_is_incomplete(tmp_path):
    c = _copy_run(O1_1214, tmp_path / "c")
    (c / "sonuc_meta.json").unlink()
    assert sk.main(["--cikti", str(c)]) == 3


def test_t9b_changed_reference_is_incomplete(tmp_path, monkeypatch):
    refs = json.loads(json.dumps(sk.REFERANSLAR))
    refs["tidl"]["sonuc"] = [refs["tidl"]["sonuc"][0], "0" * 64]
    monkeypatch.setattr(sk, "REFERANSLAR", refs)
    r = sk.karsilastir(_copy_run(O1_1214, tmp_path / "c"))
    assert r["karar"] == sk.EKSIK and "referans dosyası değişmiş" in r["nedenler"][0]


@pytest.mark.parametrize("mutate", ["header", "rows", "backend"])
def test_t9c_malformed_inputs_are_incomplete(tmp_path, mutate):
    c = _copy_run(O1_1214, tmp_path / "c")
    if mutate == "header":
        rows = _read_rows(c / "tahminler.csv")
        rows[0][3] = "confidence"
        _write_rows(c / "tahminler.csv", rows)
    elif mutate == "rows":
        _write_rows(c / "tahminler.csv", _read_rows(c / "tahminler.csv")[:-1])
    else:
        m = json.loads((c / "sonuc_meta.json").read_text(encoding="utf-8"))
        m["backend"]["active"] = "gpu"
        (c / "sonuc_meta.json").write_text(json.dumps(m), encoding="utf-8")
    assert sk.karsilastir(c)["karar"] == sk.EKSIK


@pytest.mark.parametrize("value", ["nan", "NaN", "inf", "-Infinity"])
def test_t9d_non_finite_confidence_is_incomplete_not_crash(tmp_path, value):
    c = _copy_run(O1_1214, tmp_path / "c")
    _edit(c, "ornek_0001.csv", "guven", value, fix_f1=False)
    r = sk.karsilastir(c)
    assert r["karar"] == sk.EKSIK and "sonlu" in r["nedenler"][0]
    assert sk.main(["--cikti", str(c)]) == 3


def test_t9e_unexpected_error_is_incomplete_exit_3_not_1(tmp_path, monkeypatch, capsys):
    c = _copy_run(O1_1214, tmp_path / "c")

    def boom(*_a, **_k):
        raise PermissionError("izin yok")

    monkeypatch.setattr(sk, "sha256", boom)
    out = tmp_path / "rapor.json"
    assert sk.main(["--cikti", str(c), "--json", str(out)]) == 3
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["karar"] == sk.EKSIK and rep["nedenler"] == ["beklenmeyen hata: PermissionError"]
    assert "Traceback" not in capsys.readouterr().out


def _fake_tree(tmp_path: Path):
    repo = tmp_path / "repo"
    team = repo / "takimlar" / "0rce"
    team.mkdir(parents=True)
    older = _copy_run(O1_1211, repo / "sonuclar" / "20261211-205412" / "0rce" / "cikti")
    newer = _copy_run(O1_1214, repo / "sonuclar" / "20261220-101500" / "0rce" / "cikti")
    (repo / "sonuclar" / "20261219-000000" / "baska").mkdir(parents=True)  # another team's run: ignored
    os.utime(older.parent.parent, (1_000_000, 1_000_000))
    os.utime(newer.parent.parent, (2_000_000, 2_000_000))
    os.utime(repo / "sonuclar" / "20261219-000000", (3_000_000, 3_000_000))
    shutil.copy(O1_1214.parent / "durum.json", newer.parent / "durum.json")
    return repo, team, newer


def test_t10_discovery_and_no_absolute_paths(tmp_path):
    repo, team, newer = _fake_tree(tmp_path)
    assert sk.find_cikti(team, repo, env={}) == newer
    env_dir = _copy_run(O1_1211_R2, tmp_path / "env_cikti")
    assert sk.find_cikti(team, repo, env={"CIKTI_DIZINI": str(env_dir)}) == env_dir
    assert sk.find_cikti(team, repo, env={"CIKTI_DIZINI": str(tmp_path / "bos")}) == newer
    out = tmp_path / "rapor.json"
    code = sk.main(["--model-dir", str(ROOT / "model"), "--json", str(out)], team=team, repo=repo, env={},
                   ref_root=ROOT)
    assert code == 0
    text = out.read_text(encoding="utf-8")
    rep = json.loads(text)
    assert rep["karar"] == sk.AYNI and rep["kosu"]["cikti"] == "sonuclar/20261220-101500/0rce/cikti"
    assert rep["kosu"]["durum_json"]["commit_disi_degisiklik"] is False
    assert str(tmp_path) not in text and str(Path.home()) not in text
    assert not re.search(r"(/Users/[A-Za-z]|/home/[a-z]|/private/|/tmp/|[A-Za-z]:\\\\)", text)


def test_t10b_newest_run_without_outputs_is_not_skipped(tmp_path):
    repo, team, newer = _fake_tree(tmp_path)
    for f in FILES:
        (newer / f).unlink()
    assert sk.main([], team=team, repo=repo, env={}, ref_root=ROOT) == 3


def test_t10c_nothing_found_is_incomplete(tmp_path, capsys):
    team = tmp_path / "repo" / "takimlar" / "0rce"
    team.mkdir(parents=True)
    assert sk.main([], team=team, repo=tmp_path / "repo", env={}) == 3
    assert "Koşu: yok " in capsys.readouterr().out


def test_t11_constants_match_manifest_and_gate():
    m = json.loads((ROOT / "model" / "manifest.json").read_text(encoding="utf-8"))
    assert sk.ONNX_SHA256 == m["onnx_sha256"] == m["extra"]["tidl"]["onnx_sha256"]
    assert sk.MODEL_VERSION == m["model_version"] and tuple(m["classes"]) == sk.CLASSES
    gate = (ROOT / "scripts" / "quality_gate.sh").read_text(encoding="utf-8")
    assert re.search(r"^FROZEN_ONNX_SHA=(\w+)", gate, re.M).group(1) == sk.ONNX_SHA256
    ref_meta = json.loads((ROOT / sk.REFERANSLAR["tidl"]["meta"][0]).read_text(encoding="utf-8"))
    assert ref_meta["tidl_compile"]["files"] == m["extra"]["tidl"]["files"]
    adr = (ROOT / "docs" / "adr" / "0032-sonuc-karsilastirici.md").read_text(encoding="utf-8")
    for spec in sk.REFERANSLAR.values():
        for key in ("tahminler", "sonuc", "meta"):
            assert spec[key][1] in adr
    for f in sk.SINIR_DOSYALARI:
        assert f in adr
    assert sk.ONNX_SHA256 in adr


def test_border_files_are_the_committed_tidl_cpu_disagreements():
    tidl = {r[0]: r[2] for r in _read_rows(O1_1214 / "tahminler.csv")[1:]}
    cpu = {r[0]: r[2] for r in _read_rows(CPU_CSV)[1:]}
    assert sorted(n for n in tidl if tidl[n] != cpu[n]) == sorted(sk.SINIR_DOSYALARI)


def test_macro_f1_matches_package_metrics():
    np = pytest.importorskip("numpy")
    from tiny_aero.metrics import classification_report

    rows = sk.read_predictions(CPU_CSV)
    cls = list(sk.CLASSES)
    y = [cls.index(r["gercek"]) for r in rows.values()]
    p = [cls.index(r["tahmin"]) for r in rows.values()]
    p[0] = (p[0] + 1) % 3
    rows[next(iter(rows))]["tahmin"] = cls[p[0]]
    want = round(float(classification_report(y, p, cls)["macro_f1"]), 6)
    assert sk.macro_f1(rows) == want and np is not None


def test_stdlib_only_imports():
    tree = ast.parse((SCRIPTS / "sonuc_karsilastir.py").read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    allowed = {"__future__", "argparse", "csv", "decimal", "hashlib", "json", "os", "pathlib", "sys", "typing"}
    assert mods <= allowed, mods - allowed


def test_cli_subprocess_exit_code_and_json(tmp_path):
    out = tmp_path / "r.json"
    p = subprocess.run([sys.executable, "-I", str(SCRIPTS / "sonuc_karsilastir.py"), "--cikti", str(O1_1211),
                        "--json", str(out)], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    assert "KARAR: AYNI" in p.stdout
    assert json.loads(out.read_text(encoding="utf-8"))["kosu"]["cikti"] == \
        "benchmarks/o1_2026-12-11/resmi_calistir/0rce/cikti"
