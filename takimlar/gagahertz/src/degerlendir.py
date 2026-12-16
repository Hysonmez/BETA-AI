#!/usr/bin/env python3
"""Öğrenci modelini test setinde çalıştırır ve sonuc.json yazar. Kartta (internetsiz) çalışır.

Bağımlılık: Python standart kütüphanesi + numpy + onnxruntime (referans imajda sistemde, TIDL'li).
Varsayılan sağlayıcı CPU'dur: 8-bit TIDL derlemesi kartta yanlış sonuç veriyor (README, "TIDL bulgusu").
Hızlandırıcı yalnız --saglayici tidl ile açılır: onnxruntime TIDLExecutionProvider (C7x/MMA) ve
model/ogrenci-tidl artifact'ları; biri yoksa hata verir. --saglayici otomatik: TIDL varsa TIDL, yoksa CPU.

Örnek başına gecikme = log-mel (CPU, numpy) + çıkarım (TIDL ya da CPU) + softmax; WAV okuma hariç.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrikler  # noqa: E402
from onisleme import girdi, wav_oku  # noqa: E402

ISINMA = 5


def oturum_ac(model_dizini, saglayici):
    import onnxruntime as ort
    onnx_yolu = model_dizini / "ogrenci.onnx"
    artifact = model_dizini / "ogrenci-tidl"
    mevcut = ort.get_available_providers()
    secenek = ort.SessionOptions()
    if saglayici in ("otomatik", "tidl") and "TIDLExecutionProvider" in mevcut and artifact.is_dir():
        tidl = {"artifacts_folder": str(artifact), "debug_level": 0}
        if os.environ.get("TIDL_TOOLS_PATH"):   # yalnız PC'de TIDL emülasyonu (x86); kartta tanımsız
            tidl["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
        oturum = ort.InferenceSession(
            str(onnx_yolu), sess_options=secenek,
            providers=["TIDLExecutionProvider", "CPUExecutionProvider"], provider_options=[tidl, {}])
        return oturum, "TIDL"
    if saglayici == "tidl":
        raise SystemExit(f"TIDL istendi ama kullanılamıyor (sağlayıcılar: {mevcut}, artifact: {artifact.is_dir()})")
    neden = "TIDLExecutionProvider yok" if "TIDLExecutionProvider" not in mevcut else f"{artifact} yok"
    if saglayici == "otomatik":
        print(f"UYARI: {neden}; CPUExecutionProvider kullanılıyor (hızlandırıcı YOK).", file=sys.stderr)
    return ort.InferenceSession(str(onnx_yolu), sess_options=secenek, providers=["CPUExecutionProvider"]), "CPU"


def ti_dokum(oturum):
    """TIDL alt graf süreleri (get_TI_benchmark_data): hızlandırıcıdaki süre ve kopyalama, ms."""
    try:
        v = oturum.get_TI_benchmark_data()
    except Exception:  # CPU oturumunda ya da eski sürümde yok
        return {}
    toplam = (v["ts:run_end"] - v["ts:run_start"]) / 1e6
    hiz, kopya = 0.0, 0.0
    for anahtar in v:
        if anahtar.startswith("ts:subgraph_") and anahtar.endswith("_proc_start"):
            on = anahtar[:-len("_proc_start")]
            hiz += (v[on + "_proc_end"] - v[anahtar]) / 1e6
            kopya += (v[on + "_copy_in_end"] - v[on + "_copy_in_start"] + v[on + "_copy_out_end"]
                      - v[on + "_copy_out_start"]) / 1e6
    return {"oturum_ms": toplam, "hizlandirici_ms": hiz, "kopyalama_ms": kopya}


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(Path(__file__).resolve().parents[1] / "model"))
    p.add_argument("--test-seti", required=True)
    p.add_argument("--cikti", required=True)
    p.add_argument("--saglayici", choices=["cpu", "tidl", "otomatik"], default="cpu")
    a = p.parse_args()
    model_dizini, test, cikti = Path(a.model), Path(a.test_seti), Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)

    siniflar = [s.strip() for s in (model_dizini / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    sinif_no = {s: i for i, s in enumerate(siniflar)}
    with open(test / "etiketler.csv", encoding="utf-8") as f:
        ornekler = [(r["dosya"], r["sinif"]) for r in csv.DictReader(f)]
    bilinmeyen = {s for _, s in ornekler if s not in sinif_no}
    if bilinmeyen:
        raise SystemExit(f"Modelin bilmediği sınıflar: {sorted(bilinmeyen)}")

    oturum, saglayici = oturum_ac(model_dizini, a.saglayici)
    giris_adi = oturum.get_inputs()[0].name
    print(f"Sağlayıcı: {saglayici} ({oturum.get_providers()})", file=sys.stderr)

    sesler = [wav_oku(test / "girdi" / d) for d, _ in ornekler]
    for s in sesler[:ISINMA]:
        oturum.run(None, {giris_adi: girdi(s)})

    olasilik, on_isleme, cikarim, toplam, dokum = [], [], [], [], []
    bas_hepsi = time.perf_counter()
    for s in sesler:
        t0 = time.perf_counter()
        x = girdi(s)
        t1 = time.perf_counter()
        z = oturum.run(None, {giris_adi: x})[0]
        t2 = time.perf_counter()
        olasilik.append(softmax(z)[0])
        t3 = time.perf_counter()
        on_isleme.append((t1 - t0) * 1e3)
        cikarim.append((t2 - t1) * 1e3)
        toplam.append((t3 - t0) * 1e3)
        if saglayici == "TIDL":
            dokum.append(ti_dokum(oturum))
    sure = time.perf_counter() - bas_hepsi

    olasilik = np.stack(olasilik)
    etiket = np.array([sinif_no[s] for _, s in ornekler])
    m = metrikler.hepsi(olasilik, etiket)
    ek = {"top1_dogruluk": round(m["top1_dogruluk"], 4), "makro_f1": round(m["makro_f1"], 4),
          "on_isleme_cpu_ort_ms": round(float(np.mean(on_isleme)), 3),
          "cikarim_ort_ms": round(float(np.mean(cikarim)), 3),
          "cikarim_p95_ms": round(float(np.percentile(cikarim, 95)), 3),
          "tidl_kullanildi": 1 if saglayici == "TIDL" else 0,
          "sinif_sayisi": len(siniflar)}
    dokum = [d for d in dokum if d]
    if dokum:
        ek["hizlandirici_ort_ms"] = round(float(np.mean([d["hizlandirici_ms"] for d in dokum])), 3)
        ek["tidl_kopyalama_ort_ms"] = round(float(np.mean([d["kopyalama_ms"] for d in dokum])), 3)
        ek["ort_oturum_ort_ms"] = round(float(np.mean([d["oturum_ms"] for d in dokum])), 3)
    sonuc = {"metrik_adi": "makro_roc_auc", "metrik_degeri": round(m["makro_roc_auc"], 4),
             "fps": round(len(sesler) / sure, 2),
             "gecikme_ort_ms": round(float(np.mean(toplam)), 3),
             "gecikme_p95_ms": round(float(np.percentile(toplam, 95)), 3),
             "ornek_sayisi": len(sesler), "ek_metrikler": ek}
    (cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with open(cikti / "tahminler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "sinif", "tahmin", "olasilik"])
        for (d, s), o in zip(ornekler, olasilik):
            w.writerow([d, s, siniflar[int(o.argmax())], f"{o.max():.4f}"])
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
