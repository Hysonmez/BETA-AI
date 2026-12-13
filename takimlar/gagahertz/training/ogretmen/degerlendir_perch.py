#!/usr/bin/env python3
"""Perch v2 (öğretmen) referansı: öğrenciyle AYNI test seti, AYNI 51 sınıf, AYNI metrikler (src/metrikler).

51 sınıf olasılığı öğrencinin damıtma hedefiyle aynı kuralla üretilir: softmax([50 türün Perch logiti, c]),
c = --kus-yok-logit (Perch logiti 0 ≈ %50). Gecikme: örnek başına (tek tek, parti 1) Perch çıkarımı,
normalleştirme dahil, WAV okuma hariç. Yalnız PC; kart CPU ölçümü için bkz. README (elle ölçülür).

Örnek:
  ~/.cache/gagahertz/venv-egitim/bin/python training/ogretmen/degerlendir_perch.py --test-seti test-seti --cikti /tmp/perch
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

TAKIM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TAKIM / "src"))
import metrikler  # noqa: E402
from onisleme import sabit_uzunluk, wav_oku  # noqa: E402

from modeli_hazirla import VARSAYILAN_MODEL  # noqa: E402
from perch import Perch  # noqa: E402

KUS_YOK = "kus_yok"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=VARSAYILAN_MODEL)
    p.add_argument("--test-seti", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--kus-yok-logit", type=float, default=0.0)
    p.add_argument("--is-parcacigi", type=int, default=4)
    a = p.parse_args()

    siniflar = [s.strip() for s in (a.test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    with (a.test_seti / "etiketler.csv").open(newline="", encoding="utf-8") as f:
        ornekler = [(r["dosya"], r["sinif"]) for r in csv.DictReader(f)]
    model = Perch(a.model, a.is_parcacigi)
    indeks = {s: i for i, s in enumerate(model.siniflar)}
    bizim = np.array([indeks[s] for s in siniflar if s != KUS_YOK])

    sesler = [sabit_uzunluk(wav_oku(a.test_seti / "girdi" / d)) for d, _ in ornekler]
    model.logitler(np.stack(sesler[:2]), parti=1)                       # ısınma
    logit, gecikme = [], []
    for s in sesler:
        t = time.perf_counter()
        logit.append(model.logitler(s[None], parti=1)[0])
        gecikme.append((time.perf_counter() - t) * 1e3)
    logit = np.stack(logit)
    tam = np.concatenate([logit[:, bizim], np.full((len(logit), 1), a.kus_yok_logit)], axis=1)
    tam = np.nan_to_num(tam, nan=-1e9)                                  # sessiz pencere → kus_yok
    olasilik = np.exp(tam - tam.max(axis=1, keepdims=True))
    olasilik /= olasilik.sum(axis=1, keepdims=True)
    etiket = np.array([siniflar.index(s) for _, s in ornekler])
    m = metrikler.hepsi(olasilik, etiket)
    sonuc = {"metrik_adi": "makro_roc_auc", "metrik_degeri": round(m["makro_roc_auc"], 4),
             "gecikme_ort_ms": round(float(np.mean(gecikme)), 2),
             "gecikme_p95_ms": round(float(np.percentile(gecikme, 95)), 2),
             "ornek_sayisi": len(ornekler),
             "ek_metrikler": {"top1_dogruluk": round(m["top1_dogruluk"], 4), "makro_f1": round(m["makro_f1"], 4),
                              "is_parcacigi": a.is_parcacigi}}
    a.cikti.mkdir(parents=True, exist_ok=True)
    (a.cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with open(a.cikti / "tahminler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya", "sinif", "tahmin", "olasilik"])
        for (d, s), o in zip(ornekler, olasilik):
            w.writerow([d, s, siniflar[int(o.argmax())], f"{o.max():.4f}"])
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
