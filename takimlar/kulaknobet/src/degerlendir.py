#!/usr/bin/env python3
"""KulakNöbet jury evaluation (called by degerlendir.sh, run by olcum/calistir.py offline on the O1).

Guarantees: always writes a schema-valid $CIKTI_DIZINI/sonuc.json (even on errors); deterministic
(sorted inputs, fixed thresholds from src/esik.json); stdlib + NumPy + system onnxruntime only.

Test set layout (documented in README / test-seti/README.md):
  test-seti/siniflar.txt                       line 0 arka_plan, line 1 drone (model output order)
  test-seti/ornekler/<sinif>/*.wav             0.96 s windows, 16 kHz mono 16-bit
  test-seti/surekli/*.wav + etiketler.csv      continuous clips; dosya_adi,baslangic_s,bitis_s,sinif
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

IMPORT_HATASI = None
try:
    import numpy as np  # noqa: E402

    import ozellik  # noqa: E402
    from metrikler import ozet_metrikler, softmax  # noqa: E402
    from yumusatma import alarm_bolumleri, esik_yukle, olay_degerlendir  # noqa: E402
except Exception:  # noqa: BLE001  main() still writes a valid sonuc.json
    IMPORT_HATASI = traceback.format_exc()

METRIK_ADI = "f1_drone_0p96s_pencere"
PENCERE_KLASORLERI = ("ornekler", "pencereler", "goruntuler")
POZITIF = "drone"
HOP_S = 0.25
ZAMAN_BUTCESI_S = 900.0          # stop optional work (event clips) beyond this; jury limit is 1800 s
CPU_ALT_SUREC_PENCERE = 100
CPU_ALT_SUREC_ZAMAN_ASIMI = 180

EK_ANAHTARLAR = ("kesinlik", "duyarlilik", "dengeli_dogruluk", "roc_auc", "pr_auc", "olay_tespit_orani",
                 "yanlis_alarm_saat_basi", "yanlis_alarm_sayisi", "tespit_gecikmesi_ort_s", "ozellik_ms",
                 "model_gecikme_ort_ms", "cpu_gecikme_ort_ms", "tidl_hizlanma_x", "tidl_aktif",
                 "yapilandirma_uyumu")


def log(*a) -> None:
    print(*a, flush=True)


def sayi(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) else 0.0


def sonuc_yaz(cikti: Path, sonuc: dict) -> None:
    """Sanitise to the calistir.py schema and write atomically."""
    temiz = {"metrik_adi": str(sonuc.get("metrik_adi") or METRIK_ADI),
             "metrik_degeri": sayi(sonuc.get("metrik_degeri"))}
    for alan in ("fps", "gecikme_ort_ms", "gecikme_p95_ms"):
        temiz[alan] = sayi(sonuc.get(alan))
    temiz["ornek_sayisi"] = int(sayi(sonuc.get("ornek_sayisi")))
    temiz["ek_metrikler"] = {str(k): sayi(v) for k, v in (sonuc.get("ek_metrikler") or {}).items()}
    cikti.mkdir(parents=True, exist_ok=True)
    gecici = cikti / "sonuc.json.tmp"
    gecici.write_text(json.dumps(temiz, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(gecici, cikti / "sonuc.json")


def pencere_hazirla(x: np.ndarray, sr: int) -> tuple[np.ndarray, bool]:
    """Bring a test file to exactly 15,360 samples at 16 kHz. Returns (window, was_adjusted)."""
    if sr != ozellik.SR:
        x = ozellik.yeniden_ornekle(x, sr, ozellik.SR)
    n = x.shape[0]
    if n == ozellik.PENCERE:
        return x, False
    if n > ozellik.PENCERE:
        bas = (n - ozellik.PENCERE) // 2
        return x[bas:bas + ozellik.PENCERE], True
    eksik = ozellik.PENCERE - n
    return np.pad(x, (eksik // 2, eksik - eksik // 2)), True


def test_dosyalari(test_seti: Path) -> tuple[list[str], list[tuple[Path, int]]]:
    siniflar = [s.strip() for s in (test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines()
                if s.strip() and not s.startswith("#")]
    if POZITIF not in siniflar:
        raise ValueError(f"siniflar.txt must contain '{POZITIF}': {siniflar}")
    klasor = next((test_seti / k for k in PENCERE_KLASORLERI if (test_seti / k).is_dir()), None)
    dosyalar = []
    if klasor is not None:
        for sinif in sorted(p.name for p in klasor.iterdir() if p.is_dir()):
            if sinif not in siniflar:
                log(f"[uyari] class folder not in siniflar.txt, skipped: {sinif}")
                continue
            etiket = int(sinif == POZITIF)
            dosyalar += [(p, etiket) for p in sorted((klasor / sinif).glob("*.wav"))]
    return siniflar, dosyalar


def kaynak_metrikleri(test_seti: Path, satirlar: list, esik: float) -> dict:
    """Per-source window metrics from test-seti/kaynaklar.csv (dosya -> kaynak), as numeric ek_metrikler keys:
    pencere_<k>, and where the source has drones f1_/duyarlilik_<k>, where it has background yanlis_pozitif_orani_<k>,
    with both dengeli_dogruluk_<k>. Empty dict when there is no kaynaklar.csv (the headline metric is unaffected)."""
    yol = test_seti / "kaynaklar.csv"
    if not yol.is_file():
        return {}
    with open(yol, encoding="utf-8", newline="") as f:
        harita = {r["dosya"].strip(): r.get("kaynak", "").strip() for r in csv.DictReader(f)}
    gruplar: dict[str, list] = {}
    for dosya, etiket, pd, *_ in satirlar:
        k = "".join(c if c.isalnum() else "_" for c in harita.get(dosya, "bilinmiyor").lower()) or "bilinmiyor"
        gruplar.setdefault(k, []).append((etiket, pd))
    ek = {}
    for k, v in sorted(gruplar.items()):
        y = np.array([e for e, _ in v])
        m = ozet_metrikler(y, np.array([p for _, p in v]), esik)
        ek[f"pencere_{k}"] = float(len(v))
        if y.sum():
            ek[f"f1_{k}"], ek[f"duyarlilik_{k}"] = m["f1"], m["duyarlilik"]
        if (y == 0).sum():
            ek[f"yanlis_pozitif_orani_{k}"] = m["yanlis_pozitif_orani"]
        if y.sum() and (y == 0).sum():
            ek[f"dengeli_dogruluk_{k}"] = m["dengeli_dogruluk"]
        log(f"[kaynak] {k}: n={len(v)} drone={int(y.sum())} F1={m['f1']:.4f} R={m['duyarlilik']:.4f} "
            f"FPR={m['yanlis_pozitif_orani']:.4f} tp={m['tp']} fp={m['fp']} tn={m['tn']} fn={m['fn']}")
    return ek


def kimlik_kontrol(norm_yolu: Path, esik_yolu: Path, onnx_meta: dict) -> int:
    """1 if model.onnx, normalizasyon.json and esik.json come from the same training run, else 0 (loud log)."""
    n = json.loads(norm_yolu.read_text(encoding="utf-8"))
    e = json.loads(esik_yolu.read_text(encoding="utf-8"))
    kimlikler = {"onnx": onnx_meta.get("model_kimligi", ""), "normalizasyon": n.get("model_kimligi", ""),
                 "esik": e.get("model_kimligi", "")}
    gecici = [ad for ad, d in (("normalizasyon", n), ("esik", e)) if str(d.get("durum", "")).startswith("GECICI")]
    if gecici or len(set(kimlikler.values())) != 1 or not kimlikler["onnx"]:
        log("!" * 70 + f"\n[uyari] CONFIGURATION MISMATCH: model ids {kimlikler}, placeholder files {gecici}.\n"
            "Results are NOT trustworthy. Run training/model_kur.py with the trained run.\n" + "!" * 70)
        return 0
    log(f"[model] configuration consistent: {kimlikler['onnx']}")
    return 1


def model_yollari(takim: Path, gecici: Path) -> tuple[Path, Path | None]:
    model = takim / "model"
    onnx = model / "model.onnx"
    if not onnx.is_file():
        raise FileNotFoundError(f"model.onnx not found in {model} (installed by training/model_kur.py)")
    art = None
    for aday in (model / "tidl_artifacts", model / "artifacts"):
        if aday.is_dir():
            art = aday
            break
    tarball = model / "tidl_artifacts.tar.gz"
    if art is None and tarball.is_file():
        from cikarim import artifacts_ac
        try:                       # extract into the (work copy's) model/ folder, not into the results folder
            art = artifacts_ac(tarball, model / "_tidl_artifacts")
        except OSError:
            art = artifacts_ac(tarball, gecici / "tidl_artifacts")
    return onnx, art


def cpu_gecikme_olc(onnx: Path, dosyalar: list[Path], norm_yolu: Path) -> dict:
    """Child-process mode: CPU-only latency over up to N windows (keeps TIDL session out of this process)."""
    from cikarim import Cikarici
    norm = ozellik.normalizasyon_yukle(norm_yolu)
    girisler = []
    for p in dosyalar[:CPU_ALT_SUREC_PENCERE]:
        x, sr = ozellik.wav_oku(p)
        girisler.append(ozellik.ozellik(pencere_hazirla(x, sr)[0], norm))
    sureler = []
    with Cikarici(onnx, tidl=False, log=lambda *a: None) as c:
        for i, g in enumerate(girisler):
            t = time.perf_counter()
            c(g)
            if i:
                sureler.append((time.perf_counter() - t) * 1e3)
    return {"cpu_gecikme_ort_ms": float(np.mean(sureler)) if sureler else 0.0, "n": len(sureler)}


def surekli_degerlendir(test_seti: Path, tahmin_et, norm, ayar: dict, baslangic: float) -> dict | None:
    klasor = test_seti / "surekli"
    etiket_dosyasi = klasor / "etiketler.csv"
    if not klasor.is_dir() or not etiket_dosyasi.is_file():
        return None
    olaylar: dict[str, list[tuple[float, float]]] = {}
    with open(etiket_dosyasi, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("sinif", POZITIF).strip() == POZITIF:
                olaylar.setdefault(r["dosya_adi"].strip(), []).append((float(r["baslangic_s"]), float(r["bitis_s"])))
    top = {"olay": 0, "tespit": 0, "yanlis_alarm": 0, "arka_plan_s": 0.0, "gecikmeler": [], "klip": 0}
    hop = int(round(HOP_S * ozellik.SR))
    for wav in sorted(klasor.glob("*.wav")):
        if time.monotonic() - baslangic > ZAMAN_BUTCESI_S:
            log(f"[uyari] time budget reached, remaining continuous clips skipped (from {wav.name})")
            break
        x, sr = ozellik.wav_oku(wav)
        if sr != ozellik.SR:
            x = ozellik.yeniden_ornekle(x, sr, ozellik.SR)
        olas = [float(softmax(tahmin_et(ozellik.ozellik(w, norm)))[1]) for w in ozellik.pencereler(x, hop)]
        bolumler = alarm_bolumleri(olas, HOP_S, ozellik.PENCERE / ozellik.SR, ayar)
        s = olay_degerlendir(bolumler, olaylar.get(wav.name, []), len(x) / ozellik.SR)
        for k in ("olay", "tespit", "yanlis_alarm", "arka_plan_s"):
            top[k] += s[k]
        top["gecikmeler"] += s["gecikmeler"]
        top["klip"] += 1
        log(f"[surekli] {wav.name}: events {s['tespit']}/{s['olay']}, false alarms {s['yanlis_alarm']}")
    return top


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", type=Path, default=Path(os.environ.get("TEST_SETI", SRC.parent / "test-seti")))
    ap.add_argument("--cikti", type=Path, default=Path(os.environ.get("CIKTI_DIZINI", "cikti")))
    ap.add_argument("--takim", type=Path, default=SRC.parent)
    ap.add_argument("--cpu", action="store_true", help="force CPU (debug)")
    ap.add_argument("--norm", type=Path, default=SRC / "normalizasyon.json")
    ap.add_argument("--esik", type=Path, default=SRC / "esik.json")
    ap.add_argument("--cpu-gecikme-alt-surec", type=Path, metavar="ONNX", help=argparse.SUPPRESS)
    ap.add_argument("--cpu-karsilastirma-yok", action="store_true", help="skip the CPU latency subprocess")
    args = ap.parse_args()

    if args.cpu_gecikme_alt_surec:   # child mode
        _, dosyalar = test_dosyalari(args.test_seti)
        print("CPU_SONUC " + json.dumps(cpu_gecikme_olc(args.cpu_gecikme_alt_surec, [p for p, _ in dosyalar],
                                                        SRC / "normalizasyon.json")))
        return 0

    baslangic = time.monotonic()
    args.cikti.mkdir(parents=True, exist_ok=True)
    sonuc = {"metrik_adi": METRIK_ADI, "metrik_degeri": 0.0, "ek_metrikler": {k: 0.0 for k in EK_ANAHTARLAR}}
    ek = sonuc["ek_metrikler"]
    cikarici = None
    try:
        if IMPORT_HATASI:
            raise RuntimeError("import failed:\n" + IMPORT_HATASI)
        log(f"[ortam] python {platform.python_version()} ({sys.executable}) numpy {np.__version__}")
        from cikarim import Cikarici, ortam_bilgisi
        log(f"[ortam] {json.dumps(ortam_bilgisi())}")
        siniflar, dosyalar = test_dosyalari(args.test_seti)
        log(f"[test] classes {siniflar}, {len(dosyalar)} windows")
        ayar = esik_yukle(args.esik)
        norm = ozellik.normalizasyon_yukle(args.norm)
        esik = float(ayar["esik"])

        gecici = args.cikti / "_calisma"
        onnx, art = model_yollari(args.takim, gecici)
        cikarici = Cikarici(onnx, art, tidl=not args.cpu, cekirdek=1, log=log)
        ek["tidl_aktif"] = cikarici.tidl_aktif
        ek["yapilandirma_uyumu"] = kimlik_kontrol(args.norm, args.esik, getattr(cikarici, "meta", {}) or {})
        log(f"[model] provider in use: {cikarici.saglayici}  (session providers {cikarici.sess.get_providers()})")

        y, p, oz_ms, mod_ms, satirlar, ayarlanan = [], [], [], [], [], 0
        for i, (yol, etiket) in enumerate(dosyalar):
            x, sr = ozellik.wav_oku(yol)
            w, degisti = pencere_hazirla(x, sr)
            ayarlanan += degisti
            t0 = time.perf_counter()
            g = ozellik.ozellik(w, norm)
            t1 = time.perf_counter()
            logit = cikarici(g)
            t2 = time.perf_counter()
            pd = float(softmax(logit)[1])
            if i:   # exclude warm-up call
                oz_ms.append((t1 - t0) * 1e3)
                mod_ms.append((t2 - t1) * 1e3)
            y.append(etiket)
            p.append(pd)
            satirlar.append((yol.relative_to(args.test_seti).as_posix(), etiket, pd, int(pd >= esik),
                             float(logit[0]), float(logit[1])))
        if ayarlanan:
            log(f"[uyari] {ayarlanan} windows were not exactly 15360 samples @16 kHz and were cropped/padded")

        if dosyalar:
            m = ozet_metrikler(np.array(y), np.array(p), esik)
            sonuc["metrik_degeri"] = m["f1"]
            for k in ("kesinlik", "duyarlilik", "dengeli_dogruluk", "roc_auc", "pr_auc"):
                ek[k] = m[k]
            uc_uca = np.array(oz_ms) + np.array(mod_ms)
            if len(uc_uca):
                sonuc["gecikme_ort_ms"] = float(uc_uca.mean())
                sonuc["gecikme_p95_ms"] = float(np.percentile(uc_uca, 95))
                sonuc["fps"] = 1000.0 / float(uc_uca.mean())
                ek["ozellik_ms"] = float(np.mean(oz_ms))
                ek["model_gecikme_ort_ms"] = float(np.mean(mod_ms))
            sonuc["ornek_sayisi"] = len(dosyalar)
            (args.cikti / "karisiklik.json").write_text(json.dumps(
                {k: m[k] for k in ("tp", "fp", "tn", "fn")} | {"esik": esik, "siniflar": siniflar}, indent=2) + "\n",
                encoding="utf-8")
            with open(args.cikti / "tahminler.csv", "w", encoding="utf-8", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["dosya", "gercek", "p_drone", "tahmin", "logit_arka_plan", "logit_drone"])
                wr.writerows(satirlar)
            log(f"[sonuc] F1={m['f1']:.4f} P={m['kesinlik']:.4f} R={m['duyarlilik']:.4f} "
                f"BA={m['dengeli_dogruluk']:.4f} tp={m['tp']} fp={m['fp']} tn={m['tn']} fn={m['fn']}")
            try:            # per-source breakdown (headline = all sources pooled); never fatal
                ek.update(kaynak_metrikleri(args.test_seti, satirlar, esik))
            except Exception:  # noqa: BLE001
                log("[uyari] per-source metrics failed:\n" + traceback.format_exc())
        sonuc_yaz(args.cikti, sonuc)   # checkpoint: the main metric is safe from here on

        try:
            olay = surekli_degerlendir(args.test_seti, cikarici, norm, ayar, baslangic)
            if olay:
                ek["olay_tespit_orani"] = olay["tespit"] / olay["olay"] if olay["olay"] else 0.0
                ek["yanlis_alarm_sayisi"] = olay["yanlis_alarm"]
                ek["yanlis_alarm_saat_basi"] = (olay["yanlis_alarm"] / (olay["arka_plan_s"] / 3600.0)
                                                if olay["arka_plan_s"] > 0 else 0.0)
                ek["tespit_gecikmesi_ort_s"] = float(np.mean(olay["gecikmeler"])) if olay["gecikmeler"] else 0.0
                log(f"[surekli] total: {olay}")
        except Exception:  # noqa: BLE001
            log("[hata] continuous-clip evaluation failed:\n" + traceback.format_exc())
        sonuc_yaz(args.cikti, sonuc)

        if cikarici.tidl_aktif and not args.cpu_karsilastirma_yok:
            try:
                r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--test-seti", str(args.test_seti),
                                    "--cpu-gecikme-alt-surec", str(onnx)], capture_output=True, text=True,
                                   timeout=CPU_ALT_SUREC_ZAMAN_ASIMI)
                satir = next((s for s in r.stdout.splitlines() if s.startswith("CPU_SONUC ")), None)
                if satir:
                    cpu = json.loads(satir[len("CPU_SONUC "):])
                    ek["cpu_gecikme_ort_ms"] = cpu["cpu_gecikme_ort_ms"]
                    if ek["model_gecikme_ort_ms"]:
                        ek["tidl_hizlanma_x"] = cpu["cpu_gecikme_ort_ms"] / ek["model_gecikme_ort_ms"]
                    log(f"[cpu] {cpu}")
                else:
                    log(f"[uyari] CPU subprocess gave no result (rc={r.returncode}): {r.stderr[-500:]}")
            except subprocess.TimeoutExpired:
                log("[uyari] CPU latency subprocess timed out")
        elif not cikarici.tidl_aktif:
            ek["cpu_gecikme_ort_ms"] = ek["model_gecikme_ort_ms"]
            ek["tidl_hizlanma_x"] = 1.0
    except Exception:  # noqa: BLE001
        log("[hata] evaluation failed; writing sonuc.json with what was computed:\n" + traceback.format_exc())
    finally:
        if cikarici is not None:
            cikarici.kapat()
        cikarici = None
        try:
            sonuc_yaz(args.cikti, sonuc)
            log(f"[bitti] sonuc.json written in {time.monotonic() - baslangic:.1f} s: "
                f"{sonuc['metrik_adi']}={sayi(sonuc['metrik_degeri']):.4f}")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001  last resort: never leave without sonuc.json
        traceback.print_exc()
        cikti = Path(os.environ.get("CIKTI_DIZINI", "cikti"))
        try:
            sonuc_yaz(cikti, {"metrik_adi": METRIK_ADI, "metrik_degeri": 0.0})
        except Exception:  # noqa: BLE001
            pass
        sys.exit(0)
