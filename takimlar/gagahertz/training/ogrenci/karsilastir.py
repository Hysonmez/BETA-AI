#!/usr/bin/env python3
"""Ayar karşılaştırması: aynı ayarın farklı tohumlarını toplayıp doğrulama ve test için ortalama ± std yazar.

Ayar YALNIZ doğrulama sütunlarına göre seçilir; test sütunları raporlama içindir. Her koşudan en_iyi.pt
(en iyi doğrulama AUC'li dönem) kullanılır. std: örneklem standart sapması (n-1). Yalnız PC, float model.

Örnek (her grup: ad=koşu dizinleri):
  $py training/ogrenci/karsilastir.py "alfa 1,0"=a1.0-t0,a1.0-t1,a1.0-t2 "alfa 0,5"=a0.5-t0,a0.5-t1,a0.5-t2 \\
      --kok ~/.cache/gagahertz/veri/ogrenci/alfa
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

TAKIM = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(TAKIM / "src"), str(Path(__file__).resolve().parent)]
import metrikler  # noqa: E402
from model import Ogrenci  # noqa: E402
from onisleme import girdi, wav_oku  # noqa: E402

METRIKLER = [("makro_roc_auc", "AUC"), ("top1_dogruluk", "top-1"), ("makro_f1", "F1")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("grup", nargs="+", help="ad=dizin1,dizin2,...")
    p.add_argument("--kok", default=".", help="koşu dizinlerinin üst dizini")
    p.add_argument("--test-seti", default=str(TAKIM / "test-seti"))
    a = p.parse_args()
    test = Path(a.test_seti)
    siniflar = (test / "siniflar.txt").read_text(encoding="utf-8").split("\n")
    no = {s.strip(): i for i, s in enumerate(siniflar) if s.strip()}
    with open(test / "etiketler.csv", encoding="utf-8") as f:
        satir = list(csv.DictReader(f))
    y = np.array([no[r["sinif"]] for r in satir])
    x = torch.from_numpy(np.concatenate([girdi(wav_oku(test / "girdi" / r["dosya"])) for r in satir]))

    print("| Ayar | " + " | ".join(f"{b} {ad}" for b in ("Doğrulama", "Test") for _, ad in METRIKLER) + " |")
    print("| --- |" + " ---: |" * (2 * len(METRIKLER)))
    for g in a.grup:
        ad, dizinler = g.split("=", 1)
        degerler = []
        for d in dizinler.split(","):
            ck = torch.load(Path(a.kok).expanduser() / d / "en_iyi.pt", map_location="cpu", weights_only=False)
            ayar = ck["ayar"]
            m = Ogrenci(51, tuple(map(int, ayar["kanallar"].split(","))), tuple(map(int, ayar["tekrar"].split(","))))
            m.load_state_dict(ck["model"])
            m.eval()
            with torch.no_grad():
                t = metrikler.hepsi(torch.cat([m(b).softmax(1) for b in x.split(64)]).numpy(), y)
            degerler.append([ck["dogrulama"][k] for k, _ in METRIKLER] + [t[k] for k, _ in METRIKLER])
            print(d, "dönem", ck["donem"], np.round(degerler[-1], 4), file=sys.stderr)
        v = np.array(degerler)
        std = v.std(axis=0, ddof=1) if len(v) > 1 else np.zeros(v.shape[1])
        print(f"| {ad} | " + " | ".join(f"{o:.3f} ± {s:.3f}".replace(".", ",") for o, s in zip(v.mean(0), std)) + " |")


if __name__ == "__main__":
    main()
