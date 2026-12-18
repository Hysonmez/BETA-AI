#!/usr/bin/env python3
"""
TIDL kalibrasyonu icin EGITIM bolumunden esit aralikli N kare secer.

Neden boyle:
  - TIDL'in egitim sonrasi nicemlemesi (PTQ) "representative calibration data"
    ister (TI, docs/tidl_fsg_quantization.md).  Kareler dalisin tek bir anindan
    gelirse olculen sayi araliklari dar kalir.  Ilk denemede 20 kare dalisin
    ilk 16 saniyesinden gelmisti; bu betik onu duzeltmek icin yazildi.
  - Yalnizca egitim bolumunden secer.  Dogrulama ya da test karesi kalibrasyona
    girerse test seti dolayli yoldan modele sizar.
  - Bolme, egitimdeki veri.py'nin zamansal_bol fonksiyonuyla birebir aynidir.

Kullanim:
    python3 kalibrasyon_sec.py --veri <SubPipe Segmentation klasoru> \\
        --kare 50 --cikti kalibrasyon_50
"""
import argparse
import os
import shutil

import numpy as np

from veri import ciftleri_bul, zamansal_bol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True, help="SubPipe segmentation klasoru")
    ap.add_argument("--kare", type=int, default=50)
    ap.add_argument("--cikti", default="kalibrasyon")
    ap.add_argument("--tampon", type=int, default=20)
    a = ap.parse_args()

    ciftler = ciftleri_bul(a.veri)
    if not ciftler:
        raise SystemExit(f"'{a.veri}' icinde *_label.png yok.")
    egitim = zamansal_bol(ciftler, tampon=a.tampon)["egitim"]
    n = min(a.kare, len(egitim))
    sira = np.unique(np.linspace(0, len(egitim) - 1, n).round().astype(int))

    if os.path.isdir(a.cikti) and os.listdir(a.cikti):
        raise SystemExit(f"{a.cikti} bos degil.  Eski karelerle karismasin diye "
                         f"bos bir klasor ver (ilk denemedeki 39 dosya hatasi).")
    os.makedirs(a.cikti, exist_ok=True)

    for j, i in enumerate(sira, 1):
        _, goruntu, _ = egitim[i]
        uzanti = os.path.splitext(goruntu)[1].lower()
        shutil.copy2(goruntu, os.path.join(a.cikti, f"kal_{j:03d}{uzanti}"))

    t0, t1 = egitim[sira[0]][0], egitim[sira[-1]][0]
    print(f"toplam {len(ciftler)} cift -> egitim {len(egitim)} -> secilen {len(sira)} kare")
    print(f"kapsadigi sure: {(t1 - t0) / 60:.1f} dakika   ({a.cikti}/)")


if __name__ == "__main__":
    main()
