"""Eğitilmiş bir PyTorch kontrol noktasını etiketli gerçek fotoğraflarda dener.

  python foto_dene.py --mimari sifirdan --agirlik ~/saat/calismalar/sifirdan/en_iyi.pt --klasor /yol/etiketli

Klasörde etiketler.csv (dosya_adi,deger; deger = 12:00'dan itibaren dakika) bulunmalı.
Her fotoğraf için tahmini, gerçek değeri ve hatayı yazar; isteğe bağlı olarak --kayit ile
modelin gördüğü 224x224 kareleri tahminleriyle birlikte bir ızgara görüntüsüne kaydeder.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from egit import MIMARILER, model_kur
from ortak import dairesel_hata, dakika_metin, on_isle, vektorden_dakika


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimari", choices=MIMARILER, required=True)
    ap.add_argument("--agirlik", type=Path, required=True)
    ap.add_argument("--klasor", type=Path, required=True)
    ap.add_argument("--kayit", type=Path, default=None)
    a = ap.parse_args()

    model = model_kur(a.mimari)
    model.load_state_dict(torch.load(a.agirlik, map_location="cpu"))
    model.eval()

    satirlar = list(csv.DictReader(open(a.klasor / "etiketler.csv", encoding="utf-8")))
    kareler, hatalar = [], []
    for s in satirlar:
        img = on_isle(cv2.imread(str(a.klasor / s["dosya_adi"])))
        x = torch.from_numpy(img.transpose(2, 0, 1)[None].astype(np.float32))
        with torch.no_grad():
            t = float(vektorden_dakika(model(x).numpy())[0])
        g = float(s["deger"])
        h = float(dairesel_hata(t, g))
        hatalar.append(h)
        print(f"{s['dosya_adi'][:40]:<40} gerçek {dakika_metin(g)}  tahmin {dakika_metin(t)}  hata {h:6.1f} dk")
        kareler.append((img, f"{dakika_metin(t)} ({dakika_metin(g)})"))
    print(f"ORTALAMA HATA: {np.mean(hatalar):.1f} dk | MEDYAN: {np.median(hatalar):.1f} dk | "
          f"5 dk içinde: {np.mean(np.array(hatalar) <= 5):.0%}")

    if a.kayit:
        B = 224
        izgara = np.full((B + 22, B * len(kareler), 3), 255, np.uint8)
        for i, (img, yazi) in enumerate(kareler):
            izgara[:B, i * B:(i + 1) * B] = img[:, :, ::-1]
            cv2.putText(izgara, yazi, (i * B + 4, B + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(a.kayit), izgara)


if __name__ == "__main__":
    main()
