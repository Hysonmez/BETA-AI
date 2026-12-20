#!/usr/bin/env python3
"""test-seti/kayitlar/<sinif>/*.csv (rtl_power kayıtları) üzerinde ONNX modelini çalıştırır, sonuc.json yazar.
Gereksinim: numpy, onnxruntime (referans ortamda hazır). İnternet gerekmez.
Birincil metrik: makro F1 (sınıflar dengesiz: ortam 3, telefon 9, kamera 3 kayıt).
"""
import argparse, glob, json, os, sys, time
import numpy as np
import onnxruntime as ort

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ozellik import csv_ozellik


def makro_f1(y, p, k):
    f = []
    for c in range(k):
        tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum()); fn = int(((p != c) & (y == c)).sum())
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)), f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", default=os.path.join(KOK, "test-seti"))
    ap.add_argument("--sonuc", default=os.path.join(KOK, "sonuc.json"))
    ap.add_argument("--model", default=os.path.join(KOK, "model", "model.onnx"))
    a = ap.parse_args()
    meta = json.load(open(os.path.join(os.path.dirname(a.model), "model_meta.json")))
    siniflar = [s.strip() for s in open(os.path.join(a.test_seti, "siniflar.txt"), encoding="utf-8") if s.strip()]
    if siniflar != meta["siniflar"]:
        sys.exit(f"siniflar.txt ({siniflar}) model sınıflarıyla ({meta['siniflar']}) aynı olmalı")
    oturum = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    girdi = oturum.get_inputs()[0].name
    dosyalar = [(yol, i) for i, s in enumerate(siniflar) for yol in sorted(glob.glob(os.path.join(a.test_seti, "kayitlar", s, "*.csv")))]
    if not dosyalar:
        sys.exit("test-seti/kayitlar/ altında kayıt yok")
    csv_ozellik(dosyalar[0][0]); oturum.run(None, {girdi: np.zeros((1, len(meta["oznitelikler"])), np.float32)})  # ısınma
    y, p, sure, satirlar = [], [], [], ["dosya,gercek,tahmin,olasilik_" + ",olasilik_".join(siniflar)]
    for yol, gercek in dosyalar:
        t0 = time.perf_counter()
        x = csv_ozellik(yol).reshape(1, -1)
        olasilik, etiket = oturum.run(["olasilik", "etiket"], {girdi: x})
        sure.append((time.perf_counter() - t0) * 1000.0)
        y.append(gercek); p.append(int(etiket[0]))
        satirlar.append(f"{os.path.basename(yol)},{siniflar[gercek]},{siniflar[p[-1]]}," + ",".join(f"{v:.4f}" for v in olasilik[0]))
    y, p = np.array(y), np.array(p)
    mf1, f = makro_f1(y, p, len(siniflar))
    ek = {"dogruluk": float((y == p).mean())}
    for c, s in enumerate(siniflar):
        ek[f"duyarlilik_{s}"] = float(((p == c) & (y == c)).sum() / max(1, (y == c).sum()))
        ek[f"f1_{s}"] = f[c]
    sonuc = {"metrik_adi": "makro_f1", "metrik_degeri": round(mf1, 4), "fps": round(1000.0 / float(np.mean(sure)), 2),
             "gecikme_ort_ms": round(float(np.mean(sure)), 2), "gecikme_p95_ms": round(float(np.percentile(sure, 95)), 2),
             "ornek_sayisi": len(y), "ek_metrikler": {k: round(v, 4) for k, v in ek.items()}}
    os.makedirs(os.path.dirname(os.path.abspath(a.sonuc)), exist_ok=True)
    json.dump(sonuc, open(a.sonuc, "w"), ensure_ascii=False, indent=1)
    open(os.path.join(os.path.dirname(os.path.abspath(a.sonuc)), "tahminler.csv"), "w", encoding="utf-8").write("\n".join(satirlar) + "\n")
    print(json.dumps(sonuc, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
