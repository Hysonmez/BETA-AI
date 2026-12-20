"""Tahmin süreci bittikten sonra adlara göre eşleştir ve her örneği puanla."""

import csv
import json
from math import isfinite
from pathlib import Path
from statistics import fmean
import sys


def p95(degerler):
    dizi = sorted(degerler)
    sira = 0.95 * (len(dizi) - 1)
    i = int(sira)
    return dizi[i] + (sira - i) * (dizi[min(i + 1, len(dizi) - 1)] - dizi[i])


def oku(yol, etiket=False):
    sonuc = {}
    with yol.open(encoding="utf-8", newline="") as f:
        satirlar = csv.DictReader(f, strict=True)
        if etiket and satirlar.fieldnames != ["dosya_adi", "deger"]:
            raise ValueError("Etiket başlığı dosya_adi,deger olmalı.")
        for satir in satirlar:
            ad = satir["dosya_adi"]
            if not ad or ad in sonuc or None in satir or None in satir.values():
                raise ValueError("Eksik veya yinelenmiş CSV satırı.")
            sayilar = {k: float(v) for k, v in satir.items() if k not in ("dosya_adi", "uyari")}
            if not all(map(isfinite, sayilar.values())) or etiket and not 0 <= sayilar["deger"] <= 100:
                raise ValueError("Sayısal değer geçersiz.")
            sonuc[ad] = sayilar
    return sonuc


def puanla(tahminler, etiketler):
    p, y = oku(tahminler), oku(etiketler, etiket=True)
    if not p or p.keys() != y.keys():
        raise ValueError("Tahmin ve etiket adları bire bir eşleşmeli.")
    hata = {k: [abs(p[ad][k] - y[ad]["deger"]) for ad in p]
            for k in ("rh_30", "son", "ortalama10", "trend30")}
    sure = [v["ms"] for v in p.values()]
    return {
        "metrik_adi": "MAE_RH_30s_yuzde_puani", "metrik_degeri": fmean(hata["rh_30"]),
        "ornek_sayisi": len(p), "gecikme_ort_ms": fmean(sure), "gecikme_p95_ms": p95(sure),
        "ek_metrikler": {
            "p95_mutlak_hata": p95(hata["rh_30"]), "son_mae": fmean(hata["son"]),
            "ortalama10_mae": fmean(hata["ortalama10"]), "trend30_mae": fmean(hata["trend30"]),
            "kapsama30": fmean(p[k]["alt30"] <= y[k]["deger"] <= p[k]["ust30"] for k in p),
            "genislik30": fmean(v["ust30"] - v["alt30"] for v in p.values()),
        },
    }


if __name__ == "__main__":
    rapor = puanla(Path(sys.argv[1]), Path(sys.argv[2]))
    metin = json.dumps(rapor, allow_nan=False, indent=2)
    Path(sys.argv[3]).write_text(metin + "\n", encoding="utf-8")
    print(metin)
