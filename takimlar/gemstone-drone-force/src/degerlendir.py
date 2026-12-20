"""test-seti/ üzerinde modeli çalıştırır ve sonuc.json yazar (degerlendir.sh çağırır). İnternet gerektirmez.

Yol seçimi (--yol otomatik):
  - model/tidl/ içinde derlenmiş TIDL dosyaları varsa ve onnxruntime'da TIDLExecutionProvider bulunuyorsa: evrişimler
    C7x/MMA'da (INT8), ön işleme ve karar CPU'da;
  - yoksa: model/prop_cnn.onnx onnxruntime CPUExecutionProvider ile (FP32, Cortex-A53).
Hangi yolun kullanıldığı sonuc.json'da ek_metrikler.hizlandirici (1/0) ve tahminler.csv'nin yanında yol.txt'de yazar.
Ayrıca karşılaştırma için aynı pencereler yalnız CPU ile de çalıştırılır (ek_metrikler.cpu_*).

Gecikme: bir pencerenin CSV'den okunmuş ivmesinden karara kadar geçen süre (ön işleme + çıkarım); dosya okuma dahil
değil. FPS = 1000 / ortalama gecikme (saniyede değerlendirilebilen pencere sayısı).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ph_ortak as po  # noqa: E402


def oturum(model_dizini: Path, yol: str):
    import onnxruntime as ort
    tidl_dizini = model_dizini / "tidl"
    tidl_var = (tidl_dizini / "allowedNode.txt").is_file() and "TIDLExecutionProvider" in ort.get_available_providers()
    if yol == "tidl" and not tidl_var:
        raise SystemExit("TIDL istendi ama model/tidl/ ya da TIDLExecutionProvider yok")
    so = ort.SessionOptions()
    if yol in ("tidl", "otomatik") and tidl_var:
        try:
            s = ort.InferenceSession(str(model_dizini / "prop_cnn.onnx"),
                                     providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                     provider_options=[{"artifacts_folder": str(tidl_dizini), "debug_level": 0}, {}],
                                     sess_options=so)
            if "TIDLExecutionProvider" in s.get_providers():
                return s, True
            print("uyarı: TIDL oturumu açıldı ama sağlayıcı listesinde yok; CPU yoluna geçiliyor", file=sys.stderr)
        except Exception as hata:  # otomatik kipte CPU yolu her zaman çalışmalı
            if yol == "tidl":
                raise
            print(f"uyarı: TIDL oturumu açılamadı ({hata}); CPU yoluna geçiliyor", file=sys.stderr)
    dosya = "prop_cnn_int8.onnx" if yol == "cpu-int8" else "prop_cnn.onnx"
    return ort.InferenceSession(str(model_dizini / dosya), providers=["CPUExecutionProvider"], sess_options=so), False


def calistir(s, ornekler, isinma: int = 10):
    for acc, gaz in ornekler[:isinma]:
        s.run(None, {"imu": po.hazirla(acc, gaz)})
    skor, sure = [], []
    for acc, gaz in ornekler:
        t0 = time.perf_counter()
        z = s.run(None, {"imu": po.hazirla(acc, gaz)})[0]
        sure.append((time.perf_counter() - t0) * 1e3)
        skor.append(float(np.ravel(z)[0]))
    return np.array(skor), np.array(sure)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", type=Path, required=True)
    ap.add_argument("--sonuc", type=Path, required=True)
    ap.add_argument("--model-dizini", type=Path, default=Path(__file__).resolve().parent.parent / "model")
    ap.add_argument("--yol", choices=["otomatik", "tidl", "cpu", "cpu-int8"], default="otomatik")
    ap.add_argument("--karsilastirma", action=argparse.BooleanOptionalAction, default=True,
                    help="ana yola ek olarak yalnız CPU ile de çalıştır")
    a = ap.parse_args()

    siniflar = [s.strip() for s in (a.test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    adlar, y, ornekler = [], [], []
    for ci, sinif in enumerate(siniflar):
        for f in sorted((a.test_seti / "goruntuler" / sinif).glob("*.csv")):
            _, acc, gaz = po.pencere_oku(f)
            adlar.append(f.stem)
            y.append(po.SINIFLAR.index(sinif))
            ornekler.append((acc, gaz))
    y = np.array(y)
    if not len(y):
        raise SystemExit("test-seti boş")

    s, hizlandirici = oturum(a.model_dizini, a.yol)
    skor, sure = calistir(s, ornekler)
    m = po.ikili_metrikler(y, skor, po.model_bilgisi(a.model_dizini)["cikti"]["esik"])
    kayit = np.array([n.rsplit("_w", 1)[0] for n in adlar])
    yk = np.array([y[kayit == k][0] for k in np.unique(kayit)])
    sk = np.array([(skor[kayit == k] > 0).mean() - 0.5 for k in np.unique(kayit)])
    mk = po.ikili_metrikler(yk, sk)

    ek = {"auroc": m["auroc"], "dogruluk": m["dogruluk"], "duyarlilik_arizali": m["duyarlilik"],
          "yanlis_alarm_orani": m["yanlis_alarm"], "f1_arizali": m["f1"],
          "kayit_dengeli_dogruluk": mk["dengeli_dogruluk"], "kayit_sayisi": float(len(yk)),
          "hizlandirici": 1.0 if hizlandirici else 0.0}
    if a.karsilastirma and hizlandirici:
        sc, tc = calistir(oturum(a.model_dizini, "cpu")[0], ornekler)
        mc = po.ikili_metrikler(y, sc)
        ek.update({"cpu_dengeli_dogruluk": mc["dengeli_dogruluk"], "cpu_gecikme_ort_ms": float(tc.mean()),
                   "cpu_gecikme_p95_ms": float(np.percentile(tc, 95)),
                   "tidl_cpu_karar_uyumu": float(np.mean((sc > 0) == (skor > 0)))})
    elif a.karsilastirma:
        si, ti = calistir(oturum(a.model_dizini, "cpu-int8")[0], ornekler)
        mi = po.ikili_metrikler(y, si)
        ek.update({"cpu_int8_dengeli_dogruluk": mi["dengeli_dogruluk"], "cpu_int8_gecikme_ort_ms": float(ti.mean())})

    ek = {k: float(v) for k, v in ek.items() if v == v}       # NaN atılır (JSON sayı olmalı)
    sonuc = {"metrik_adi": "dengeli_dogruluk (pencere, saglam/arizali)",
             "metrik_degeri": round(float(m["dengeli_dogruluk"]), 4),
             "fps": round(1000.0 / float(sure.mean()), 2),
             "gecikme_ort_ms": round(float(sure.mean()), 3),
             "gecikme_p95_ms": round(float(np.percentile(sure, 95)), 3),
             "ornek_sayisi": int(len(y)),
             "ek_metrikler": {k: round(v, 4) for k, v in ek.items()}}
    a.sonuc.parent.mkdir(parents=True, exist_ok=True)
    a.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with open(a.sonuc.parent / "tahminler.csv", "w", encoding="utf-8") as f:
        f.write("ornek,gercek,logit,tahmin,gecikme_ms\n")
        for n, yi, si, ti in zip(adlar, y, skor, sure):
            f.write(f"{n},{po.SINIFLAR[yi]},{si:.4f},{po.SINIFLAR[int(si > 0)]},{ti:.3f}\n")
    (a.sonuc.parent / "yol.txt").write_text(
        ("TIDL (C7x/MMA) + CPU" if hizlandirici else "yalniz CPU (onnxruntime CPUExecutionProvider)") + "\n"
        + f"onnxruntime saglayicilari: {s.get_providers()}\n", encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
