#!/usr/bin/env python3
"""ADR-0032: compare an official run (olcum/calistir.py -> degerlendir.sh) with the committed O1 reference, file by file.

    python3 takimlar/0rce/scripts/sonuc_karsilastir.py                      # newest sonuclar/*/0rce/cikti
    python3 takimlar/0rce/scripts/sonuc_karsilastir.py --cikti DIR --json out.json

Read-only and standard library only (the jury runs it with the host python3, which may not have numpy). It opens the
run's three output files (tahminler.csv, sonuc.json, sonuc_meta.json), the committed reference files (their SHA256 is
pinned below) and hashes the model/ files. It never opens test-seti/ and runs no inference.

Checks (docs/adr/0032-sonuc-karsilastirici.md):
  K0 input       run files exist and parse, exact CSV header, 480 unique rows; reference files match the pinned SHA256
  K1 artefact    ONNX / manifest / run meta SHA256 and model version; TIDL files vs manifest vs pinned reference meta
                 (TIDL rows are reported but not decisive for a CPU-backend run)
  K2 consistency macro F1 recomputed from gercek/tahmin == sonuc.json metrik_degeri (1e-6), ornek_sayisi == 480,
                 ek_metrikler.tidl_aktif agrees with sonuc_meta backend.active
  K3 files       same file set, gercek and gecerli as the reference chosen by backend; then prediction agreement,
                 max/mean |delta guven| and delta F1. The other reference is always compared too (information only).

Verdicts and exit codes: 0 AYNI, 1 BEKLENEN SAPMA (CPU yedeği | TIDL, küçük), 2 FARKLI, 3 EKSİK.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

TEAM = Path(__file__).resolve().parents[1]
REPO = TEAM.parent.parent

HEADER = ["dosya_adi", "gercek", "tahmin", "guven", "gecerli", "dogrulayici_bulgulari"]
N_EXPECTED = 480
CLASSES = ("normal", "abnormal_vibration", "impact_or_shock")
ONNX_SHA256 = "3f25a9a156d0f52fd25bf34c7dd8467654e366f3574544c1d92228cee5031853"
MODEL_VERSION = "tmn-w-375hz-dcyf-sev-v2"
# documented TIDL <-> CPU disagreements of the frozen model (all normal <-> abnormal_vibration)
SINIR_DOSYALARI = ("ornek_0093.csv", "ornek_0210.csv", "ornek_0244.csv", "ornek_0293.csv",
                   "ornek_0354.csv", "ornek_0403.csv", "ornek_0443.csv", "ornek_0468.csv")

_TIDL_DIR = "benchmarks/o1_2026-12-14/resmi_calistir_temiz/0rce/cikti/"
REFERANSLAR: Dict[str, Dict[str, object]] = {
    "tidl": {
        "ad": "O1 TIDL, 2026-12-14 (main'in temiz klonu)",
        "tahminler": (_TIDL_DIR + "tahminler.csv",
                      "7750a11046e50c7be49047a2bad4bca6accc5961be0f78d54f1be3a33d839a23"),
        "sonuc": (_TIDL_DIR + "sonuc.json",
                  "f5e66d143aed08d3e4a1069cd059372428de4f522ea83192caec79664b130229"),
        "meta": (_TIDL_DIR + "sonuc_meta.json",
                 "d761c6fe5f8f2c4d1e79abf25251bfbc52cd8fa3960bec53a2fc03bf293e7748"),
    },
    "cpu": {
        "ad": "ARM64 CPU FP32, 2026-12-10 (O1 değil)",
        "tahminler": ("benchmarks/dogrulama_2026-12-14/tahminler_final_test_arm64_cpu.csv",
                      "10d69eb8edef186a0f01baa8063c321b17a591972afed4778fe85671a46f8f8d"),
        "sonuc": ("benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_sonuc.json",
                  "8e94c4de918d6b7bded2b9b74be8897e11199c77bc37ee33eacc542a95599703"),
        "meta": ("benchmarks/final_test_2026-12-10_v2/arm64_cpu_calistir_meta.json",
                 "16e71730fcc9ef08e277e9c0f017137659f5554f5c4c2533914da49625a548cb"),
    },
}

# pre-registered tolerances (ADR-0032, not changed after a run)
K2_F1_TOL = 1e-6
CPU_MAX_DGUVEN = Decimal("0.0002")
CPU_DF1_TOL = 1e-6
TIDL_KUCUK_DF1_TOL = 0.01
_EPS = 1e-12  # float slack for the tolerance comparisons only

AYNI = "AYNI"
SAPMA_CPU = "BEKLENEN SAPMA (CPU yedeği)"
SAPMA_TIDL = "BEKLENEN SAPMA (TIDL, küçük)"
FARKLI = "FARKLI"
EKSIK = "EKSİK"
CIKIS = {AYNI: 0, SAPMA_CPU: 1, SAPMA_TIDL: 1, FARKLI: 2, EKSIK: 3}


class Eksik(Exception):
    """Input or reference missing, unparsable or changed (verdict EKSİK)."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def goster(path: Path, team: Path = TEAM, repo: Path = REPO) -> str:
    """Path for output: relative to the team folder or the repo root, else the bare name (never absolute)."""
    p = Path(os.path.abspath(path))
    for root in (team, repo):
        try:
            return p.relative_to(Path(os.path.abspath(root))).as_posix()
        except ValueError:
            continue
    return p.name


def read_predictions(path: Path) -> Dict[str, Dict[str, str]]:
    """tahminler.csv -> {dosya_adi: {gercek, tahmin, guven, gecerli}}; raises Eksik on any format problem."""
    if not path.is_file():
        raise Eksik(f"{path.name} yok")
    try:
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        raise Eksik(f"{path.name} okunamadı: {e}") from None
    if not rows or rows[0] != HEADER:
        raise Eksik(f"{path.name} başlığı beklenen değil: {rows[0] if rows else '(boş)'}")
    out: Dict[str, Dict[str, str]] = {}
    for i, r in enumerate(rows[1:], start=2):
        if len(r) != len(HEADER):
            raise Eksik(f"{path.name} satır {i}: {len(r)} alan")
        name, gercek, tahmin, guven, gecerli = r[0], r[1], r[2], r[3], r[4]
        if name in out:
            raise Eksik(f"{path.name}: {name} iki kez var")
        try:
            d = Decimal(guven)
        except InvalidOperation:
            raise Eksik(f"{path.name} satır {i}: güven sayı değil: {guven!r}") from None
        if not d.is_finite():
            raise Eksik(f"{path.name} satır {i}: güven sonlu bir sayı değil: {guven!r}")
        out[name] = {"gercek": gercek, "tahmin": tahmin, "guven": guven, "gecerli": gecerli}
    if len(out) != N_EXPECTED:
        raise Eksik(f"{path.name}: {len(out)} satır, beklenen {N_EXPECTED}")
    return out


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise Eksik(f"{path.name} yok")
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise Eksik(f"{path.name} ayrıştırılamadı: {e}") from None
    if not isinstance(obj, dict):
        raise Eksik(f"{path.name} bir JSON nesnesi değil")
    return obj


def macro_f1(rows: Mapping[str, Mapping[str, str]]) -> float:
    """Same definition as src/tiny_aero/metrics.py: mean F1 over labels present in gercek or tahmin, round 6."""
    labels = list(CLASSES) + sorted({v for r in rows.values() for v in (r["gercek"], r["tahmin"])} - set(CLASSES))
    f1s = []
    for c in labels:
        tp = sum(1 for r in rows.values() if r["gercek"] == c and r["tahmin"] == c)
        sup = sum(1 for r in rows.values() if r["gercek"] == c)
        pred = sum(1 for r in rows.values() if r["tahmin"] == c)
        if sup == 0 and pred == 0:
            continue
        p = tp / pred if pred else 0.0
        rc = tp / sup if sup else 0.0
        f1s.append(2 * p * rc / (p + rc) if (p + rc) else 0.0)
    return round(sum(f1s) / len(f1s), 6) if f1s else 0.0


def load_run(cikti: Path) -> Dict[str, object]:
    rows = read_predictions(cikti / "tahminler.csv")
    sonuc = read_json(cikti / "sonuc.json")
    meta = read_json(cikti / "sonuc_meta.json")
    for key in ("metrik_degeri", "ornek_sayisi"):
        if not isinstance(sonuc.get(key), (int, float)):
            raise Eksik(f"sonuc.json: {key} yok ya da sayı değil")
    backend = (meta.get("backend") or {}).get("active") if isinstance(meta.get("backend"), dict) else None
    if backend not in ("tidl", "cpu"):
        raise Eksik(f"sonuc_meta.json: backend.active {backend!r} (tidl ya da cpu bekleniyor)")
    durum = None
    dp = cikti.parent / "durum.json"
    if dp.is_file():
        try:
            d = json.loads(dp.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                durum = {k: d.get(k) for k in ("durum", "commit", "commit_disi_degisiklik", "baslangic")}
        except (OSError, UnicodeDecodeError, ValueError):
            durum = {"hata": "durum.json ayrıştırılamadı"}
    return {"rows": rows, "sonuc": sonuc, "meta": meta, "backend": backend, "durum": durum}


def load_reference(kind: str, ref_root: Path) -> Dict[str, object]:
    spec = REFERANSLAR[kind]
    for key in ("tahminler", "sonuc", "meta"):
        rel, want = spec[key]  # type: ignore[misc]
        p = ref_root / rel
        if not p.is_file():
            raise Eksik(f"referans dosyası yok: {rel}")
        got = sha256(p)
        if got != want:
            raise Eksik(f"referans dosyası değişmiş: {rel} (sha256 {got[:12]} ≠ sabit {want[:12]})")
    return {"ad": spec["ad"],
            "rows": read_predictions(ref_root / spec["tahminler"][0]),  # type: ignore[index]
            "sonuc": read_json(ref_root / spec["sonuc"][0]),  # type: ignore[index]
            "meta": read_json(ref_root / spec["meta"][0])}  # type: ignore[index]


def check_artifacts(run: Mapping[str, object], model_dir: Path, ref_meta: Mapping[str, object],
                    team: Path = TEAM, repo: Path = REPO) -> List[Dict[str, object]]:
    """K1 rows: {dosya, beklenen, bulunan, eslesiyor, karar_etkili}."""
    mpath = model_dir / "manifest.json"
    manifest = read_json(mpath)
    onnx = model_dir / str(manifest.get("onnx_file") or "tinymotionnet.onnx")
    if not onnx.is_file():
        raise Eksik(f"ONNX dosyası yok: {onnx.name}")
    meta = run["meta"]  # type: ignore[index]
    tidl_decides = run["backend"] == "tidl"
    rows: List[Dict[str, object]] = []

    def add(name: str, want: object, got: object, decisive: bool = True) -> None:
        rows.append({"dosya": name, "beklenen": want, "bulunan": got, "eslesiyor": want == got,
                     "karar_etkili": decisive})

    model_rel = goster(model_dir, team, repo)
    add(f"{model_rel}/{onnx.name}", ONNX_SHA256, sha256(onnx))
    add("manifest.onnx_sha256", ONNX_SHA256, manifest.get("onnx_sha256"))
    add("koşu sonuc_meta.onnx_sha256", ONNX_SHA256, meta.get("onnx_sha256"))  # type: ignore[union-attr]
    add("manifest.model_version", MODEL_VERSION, manifest.get("model_version"))
    add("koşu sonuc_meta.model_version", MODEL_VERSION, meta.get("model_version"))  # type: ignore[union-attr]
    ref_files = dict((ref_meta.get("tidl_compile") or {}).get("files") or {})  # type: ignore[union-attr]
    extra = manifest.get("extra") if isinstance(manifest.get("extra"), dict) else {}
    tidl = extra.get("tidl") if isinstance(extra.get("tidl"), dict) else {}  # type: ignore[union-attr]
    man_files = dict(tidl.get("files") or {})  # type: ignore[union-attr]
    tdir = model_dir / str(manifest.get("tidl_artifacts_dir") or "tidl")
    add("manifest extra.tidl.files", ref_files, man_files, tidl_decides)
    run_files = (meta.get("tidl_compile") or {}).get("files")  # type: ignore[union-attr]
    add("koşu sonuc_meta.tidl_compile.files", man_files, run_files, tidl_decides)
    for f in sorted(set(ref_files) | set(man_files)):
        p = tdir / f
        add(f"{model_rel}/{tdir.name}/{f}", ref_files.get(f), sha256(p) if p.is_file() else None, tidl_decides)
    return rows


def compare(run_rows: Mapping[str, Mapping[str, str]], ref_rows: Mapping[str, Mapping[str, str]]) -> Dict[str, object]:
    run_names, ref_names = set(run_rows), set(ref_rows)
    common = sorted(run_names & ref_names)
    etiket = [n for n in common if run_rows[n]["gercek"] != ref_rows[n]["gercek"]]
    gecerli = [n for n in common if run_rows[n]["gecerli"] != ref_rows[n]["gecerli"]]
    farkli = [{"dosya": n, "gercek": run_rows[n]["gercek"], "referans_tahmin": ref_rows[n]["tahmin"],
               "kosu_tahmin": run_rows[n]["tahmin"], "referans_guven": ref_rows[n]["guven"],
               "kosu_guven": run_rows[n]["guven"], "sinir_dosyasi": n in SINIR_DOSYALARI}
              for n in common if run_rows[n]["tahmin"] != ref_rows[n]["tahmin"]]
    d = [abs(Decimal(run_rows[n]["guven"]) - Decimal(ref_rows[n]["guven"])) for n in common]
    dmax = max(d) if d else Decimal(0)
    f1_run, f1_ref = macro_f1(run_rows), macro_f1(ref_rows)
    return {
        "ayni_dosya_kumesi": run_names == ref_names,
        "eksik_dosyalar": sorted(ref_names - run_names),
        "fazla_dosyalar": sorted(run_names - ref_names),
        "etiket_farki": etiket,
        "gecerli_farki": gecerli,
        "n_ortak": len(common),
        "ayni_tahmin": len(common) - len(farkli),
        "farkli_tahmin": farkli,
        "en_buyuk_dguven": float(dmax),
        "ort_dguven": round(float(sum(d) / len(d)), 6) if d else 0.0,
        "_dmax": dmax,
        "f1_kosu": f1_run,
        "f1_referans": f1_ref,
        "dF1": round(f1_run - f1_ref, 6),
    }


def find_cikti(team: Path = TEAM, repo: Path = REPO, env: Optional[Mapping[str, str]] = None) -> Path:
    """$CIKTI_DIZINI (if it holds tahminler.csv) -> newest <repo>/sonuclar/*/<team>/cikti -> <team>/cikti."""
    env = os.environ if env is None else env
    c = env.get("CIKTI_DIZINI")
    if c and (Path(c) / "tahminler.csv").is_file():
        return Path(c)
    sonuclar = repo / "sonuclar"
    if sonuclar.is_dir():
        runs = [d for d in sonuclar.iterdir() if d.is_dir() and not d.name.startswith(".") and (d / team.name).is_dir()]
        if runs:
            newest = max(runs, key=lambda d: (d.stat().st_mtime, d.name))
            return newest / team.name / "cikti"
    if (team / "cikti").is_dir():
        return team / "cikti"
    raise Eksik("koşu çıktısı bulunamadı ($CIKTI_DIZINI, sonuclar/*/" + team.name + "/cikti, " + team.name + "/cikti)")


def _public(cmp: Mapping[str, object]) -> Dict[str, object]:
    return {k: v for k, v in cmp.items() if not k.startswith("_")}


def karsilastir(cikti: Path, model_dir: Optional[Path] = None, team: Path = TEAM, repo: Path = REPO,
                ref_root: Optional[Path] = None) -> Dict[str, object]:
    """Run K0-K3 and the pre-registered rule; returns the report (JSON-serialisable, no absolute paths)."""
    model_dir = model_dir if model_dir is not None else team / "model"
    ref_root = ref_root if ref_root is not None else team
    rapor: Dict[str, object] = {"arac": "sonuc_karsilastir", "adr": "ADR-0032",
                                "kosu": {"cikti": goster(cikti, team, repo)}, "uyarilar": []}
    try:
        run = load_run(cikti)
        refs = {k: load_reference(k, ref_root) for k in ("tidl", "cpu")}
        artefakt = check_artifacts(run, model_dir, refs["tidl"]["meta"], team, repo)  # type: ignore[arg-type]
    except Eksik as e:
        rapor.update({"karar": EKSIK, "cikis_kodu": CIKIS[EKSIK], "nedenler": [str(e)],
                      "kontroller": {"K0_girdi": {"gecti": False, "ayrinti": str(e)}}})
        return rapor
    backend = str(run["backend"])
    other = "cpu" if backend == "tidl" else "tidl"
    sonuc, meta = run["sonuc"], run["meta"]  # type: ignore[index]
    rows = run["rows"]  # type: ignore[index]
    durum = run["durum"]
    rapor["kosu"].update({"backend": backend, "durum_json": durum,  # type: ignore[union-attr]
                          "onnxruntime": (meta.get("backend") or {}).get("onnxruntime_version"),  # type: ignore[union-attr]
                          "platform": meta.get("platform")})  # type: ignore[union-attr]
    if isinstance(durum, dict) and durum.get("commit_disi_degisiklik") is True:
        rapor["uyarilar"].append("durum.json: commit_disi_degisiklik=true (yalnız uyarı, karara girmez)")  # type: ignore[union-attr]
    nedenler: List[str] = []

    # K1
    k1_bad = [r for r in artefakt if r["karar_etkili"] and not r["eslesiyor"]]
    k1_info = [r for r in artefakt if not r["karar_etkili"] and not r["eslesiyor"]]
    if k1_bad:
        nedenler.append("artefakt: " + ", ".join(str(r["dosya"]) for r in k1_bad))
    if k1_info:
        rapor["uyarilar"].append("CPU koşusu: TIDL dosyaları farklı (yalnız bilgi): "  # type: ignore[union-attr]
                                 + ", ".join(str(r["dosya"]) for r in k1_info))
    # K2
    f1_hesap = macro_f1(rows)  # type: ignore[arg-type]
    f1_json = float(sonuc["metrik_degeri"])  # type: ignore[index]
    ek = sonuc.get("ek_metrikler") if isinstance(sonuc.get("ek_metrikler"), dict) else {}  # type: ignore[union-attr]
    tidl_aktif = ek.get("tidl_aktif")  # type: ignore[union-attr]
    k2 = {"f1_yeniden_hesap": f1_hesap, "f1_sonuc_json": f1_json,
          "f1_uyumlu": abs(f1_hesap - f1_json) <= K2_F1_TOL + _EPS,
          "ornek_sayisi": sonuc["ornek_sayisi"], "ornek_sayisi_uyumlu": sonuc["ornek_sayisi"] == N_EXPECTED,  # type: ignore[index]
          "tidl_aktif": tidl_aktif,
          "tidl_aktif_uyumlu": isinstance(tidl_aktif, (int, float)) and float(tidl_aktif) == (1.0 if backend == "tidl" else 0.0)}
    k2["gecti"] = bool(k2["f1_uyumlu"] and k2["ornek_sayisi_uyumlu"] and k2["tidl_aktif_uyumlu"])
    if not k2["gecti"]:
        bits = []
        if not k2["f1_uyumlu"]:
            bits.append(f"yeniden hesaplanan F1 {f1_hesap:.6f} ≠ sonuc.json {f1_json:.6f}")
        if not k2["ornek_sayisi_uyumlu"]:
            bits.append(f"ornek_sayisi {sonuc['ornek_sayisi']}")  # type: ignore[index]
        if not k2["tidl_aktif_uyumlu"]:
            bits.append(f"tidl_aktif {tidl_aktif!r} ↔ backend {backend}")
        nedenler.append("tutarsız çıktı: " + "; ".join(bits))
    # K3
    cmp = compare(rows, refs[backend]["rows"])  # type: ignore[arg-type]
    cmp2 = compare(rows, refs[other]["rows"])  # type: ignore[arg-type]
    k3_ok = bool(cmp["ayni_dosya_kumesi"] and not cmp["etiket_farki"] and not cmp["gecerli_farki"])
    if not k3_ok:
        nedenler.append("farklı test seti ya da doğrulayıcı: "
                        f"eksik {len(cmp['eksik_dosyalar'])}, fazla {len(cmp['fazla_dosyalar'])}, "  # type: ignore[arg-type]
                        f"etiket farkı {len(cmp['etiket_farki'])}, gecerli farkı {len(cmp['gecerli_farki'])}")  # type: ignore[arg-type]

    diff_names = {str(d["dosya"]) for d in cmp["farkli_tahmin"]}  # type: ignore[union-attr]
    dmax: Decimal = cmp["_dmax"]  # type: ignore[assignment]
    dF1 = float(cmp["dF1"])  # type: ignore[arg-type]
    if nedenler:
        karar = FARKLI
    elif backend == "tidl":
        if cmp["ayni_tahmin"] == N_EXPECTED and dmax == 0 and dF1 == 0.0:
            karar = AYNI
        elif diff_names <= set(SINIR_DOSYALARI) and abs(dF1) <= TIDL_KUCUK_DF1_TOL + _EPS:
            karar = SAPMA_TIDL
            nedenler.append("TIDL referansından yalnız sınır dosyalarında ya da yalnız güvende farklı "
                            "(başka O1'de SDK / ürün yazılımı farkı olabilir)")
        else:
            karar = FARKLI
            out = sorted(diff_names - set(SINIR_DOSYALARI))
            if out:
                nedenler.append(f"referansla farklı tahmin, 8 sınır dosyası dışında: {len(out)} dosya")
            if abs(dF1) > TIDL_KUCUK_DF1_TOL + _EPS:
                nedenler.append(f"|ΔF1| {abs(dF1):.6f} > {TIDL_KUCUK_DF1_TOL}")
    else:
        if cmp["ayni_tahmin"] == N_EXPECTED and dmax <= CPU_MAX_DGUVEN and abs(dF1) <= CPU_DF1_TOL + _EPS:
            karar = SAPMA_CPU
            nedenler.append("CPU yedeği: CPU referansıyla aynı; TIDL referansından farklı dosyalar: "
                            f"{len(cmp2['farkli_tahmin'])}")  # type: ignore[arg-type]
        else:
            karar = FARKLI
            if cmp["ayni_tahmin"] != N_EXPECTED:
                nedenler.append(f"CPU referansıyla farklı tahmin: {N_EXPECTED - int(cmp['ayni_tahmin'])} dosya")  # type: ignore[call-overload]
            if dmax > CPU_MAX_DGUVEN:
                nedenler.append(f"en büyük |Δgüven| {dmax} > {CPU_MAX_DGUVEN}")
            if abs(dF1) > CPU_DF1_TOL + _EPS:
                nedenler.append(f"|ΔF1| {abs(dF1):.6f} > {CPU_DF1_TOL}")

    sinir_ikincil = sorted(str(d["dosya"]) for d in cmp2["farkli_tahmin"])  # type: ignore[union-attr]
    rapor.update({
        "karar": karar, "cikis_kodu": CIKIS[karar], "nedenler": nedenler,
        "referans": {"tur": backend, "ad": refs[backend]["ad"], "tahminler": REFERANSLAR[backend]["tahminler"][0]},  # type: ignore[index]
        "kontroller": {
            "K0_girdi": {"gecti": True},
            "K1_artefakt": {"gecti": not k1_bad, "satirlar": artefakt},
            "K2_tutarlilik": k2,
            "K3_dosya": {"gecti": k3_ok},
        },
        "karsilastirma": _public(cmp),
        "ikincil": {"bilgi": True, "tur": other, "ad": refs[other]["ad"],
                    "tahminler": REFERANSLAR[other]["tahminler"][0],  # type: ignore[index]
                    "farkli_tahmin_dosyalari": sinir_ikincil,
                    "farkli_kume_8_sinir_dosyasi_mi": sinir_ikincil == sorted(SINIR_DOSYALARI),
                    **{k: v for k, v in _public(cmp2).items() if k != "farkli_tahmin"}},
    })
    return rapor


def _short(v: object) -> str:
    if isinstance(v, str) and len(v) == 64:
        return v[:12]
    if isinstance(v, dict):
        return f"{len(v)} dosya"
    return "yok" if v is None else str(v)


def yazdir(r: Mapping[str, object], out=None) -> None:
    out = sys.stdout if out is None else out
    p = lambda s="": print(s, file=out)  # noqa: E731
    k = r.get("kosu") or {}
    p("ADR-0032 sonuç karşılaştırıcı")
    p(f"Koşu: {k.get('cikti') or 'yok'}  (arka uç: {k.get('backend', '?')})")  # type: ignore[union-attr]
    d = k.get("durum_json")  # type: ignore[union-attr]
    if isinstance(d, dict) and "commit" in d:
        cdd = d.get("commit_disi_degisiklik")
        p(f"durum.json: {d.get('durum')}, commit {str(d.get('commit'))[:12]}, commit dışı değişiklik: "
          f"{'evet' if cdd is True else 'hayır' if cdd is False else cdd}")
    p(f"KARAR: {r['karar']}  (çıkış {r['cikis_kodu']})")
    for n in r.get("nedenler") or []:  # type: ignore[union-attr]
        p(f"  - {n}")
    for u in r.get("uyarilar") or []:  # type: ignore[union-attr]
        p(f"  uyarı: {u}")
    if r["karar"] == EKSIK:
        return
    ref = r["referans"]
    c = r["karsilastirma"]
    p(f"Referans: {ref['ad']}")  # type: ignore[index]
    p(f"  aynı tahmin {c['ayni_tahmin']}/{N_EXPECTED}; en büyük |Δgüven| {c['en_buyuk_dguven']:.4f}, "  # type: ignore[index]
      f"ortalama {c['ort_dguven']:.6f}; macro F1 koşu {c['f1_kosu']:.6f}, referans {c['f1_referans']:.6f}, "  # type: ignore[index]
      f"ΔF1 {c['dF1']:+.6f}")  # type: ignore[index]
    kk = r["kontroller"]
    for key, label in (("K0_girdi", "K0 girdi"), ("K1_artefakt", "K1 artefakt"), ("K2_tutarlilik", "K2 tutarlılık"),
                       ("K3_dosya", "K3 dosya")):
        p(f"  {label:<15} {'tamam' if kk[key]['gecti'] else 'FARKLI'}")  # type: ignore[index]
    p("Artefaktlar (beklenen / bulunan):")
    for a in kk["K1_artefakt"]["satirlar"]:  # type: ignore[index]
        tag = "eşleşiyor" if a["eslesiyor"] else ("farklı" if a["karar_etkili"] else "farklı (bilgi)")
        p(f"  {a['dosya']:<40} {_short(a['beklenen']):<24} {_short(a['bulunan']):<24} {tag}")
    if c["farkli_tahmin"]:  # type: ignore[index]
        p(f"Referansla farklı tahmin ({len(c['farkli_tahmin'])} dosya): ad, gerçek, referans, koşu")  # type: ignore[index]
        for f in c["farkli_tahmin"]:  # type: ignore[index]
            p(f"  {f['dosya']}  {f['gercek']:<18} {f['referans_tahmin']:<18} {f['kosu_tahmin']:<18}"
              f"{'' if f['sinir_dosyasi'] else '  (sınır dosyası değil)'}")
    for key, label in (("eksik_dosyalar", "eksik"), ("fazla_dosyalar", "fazla"), ("etiket_farki", "etiket farkı"),
                       ("gecerli_farki", "gecerli farkı")):
        if c[key]:  # type: ignore[index]
            p(f"  {label}: {', '.join(c[key])}")  # type: ignore[index]
    s = r["ikincil"]
    p(f"İkincil (bilgi): {s['ad']}: aynı tahmin {s['ayni_tahmin']}/{N_EXPECTED}, "  # type: ignore[index]
      f"ΔF1 {s['dF1']:+.6f}; farklı: {', '.join(s['farkli_tahmin_dosyalari']) or 'yok'}")  # type: ignore[index]


def main(argv: Optional[Sequence[str]] = None, team: Path = TEAM, repo: Path = REPO,
         env: Optional[Mapping[str, str]] = None, ref_root: Optional[Path] = None) -> int:
    ap = argparse.ArgumentParser(description="Resmî koşuyu commit'li O1 referansıyla dosya dosya karşılaştırır "
                                             "(ADR-0032). Çıkış: 0 AYNI, 1 BEKLENEN SAPMA, 2 FARKLI, 3 EKSİK.")
    ap.add_argument("--cikti", type=Path, help="koşunun cikti/ klasörü (varsayılan: $CIKTI_DIZINI, en yeni "
                                               "sonuclar/*/0rce/cikti, sonra takım klasöründeki cikti/)")
    ap.add_argument("--model-dir", type=Path, help="model klasörü (varsayılan: takım klasöründeki model/)")
    ap.add_argument("--json", type=Path, help="raporu bu JSON dosyasına da yaz")
    a = ap.parse_args(argv)
    try:
        cikti = a.cikti if a.cikti is not None else find_cikti(team, repo, env)
    except Eksik as e:
        rapor: Dict[str, object] = {"arac": "sonuc_karsilastir", "adr": "ADR-0032", "kosu": {"cikti": None},
                                    "uyarilar": [], "karar": EKSIK, "cikis_kodu": CIKIS[EKSIK], "nedenler": [str(e)]}
    else:
        try:
            rapor = karsilastir(cikti, a.model_dir, team, repo, ref_root)
        except Exception as e:  # noqa: BLE001 - a crash must never read as exit 1 (BEKLENEN SAPMA)
            rapor = {"arac": "sonuc_karsilastir", "adr": "ADR-0032", "kosu": {"cikti": goster(cikti, team, repo)},
                     "uyarilar": [], "karar": EKSIK, "cikis_kodu": CIKIS[EKSIK],
                     "nedenler": [f"beklenmeyen hata: {type(e).__name__}"]}
    yazdir(rapor)
    if a.json is not None:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(rapor, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return int(rapor["cikis_kodu"])  # type: ignore[call-overload]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
