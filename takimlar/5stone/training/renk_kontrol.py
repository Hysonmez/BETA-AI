"""Hazırlanmış verideki birkaç görüntüyü maskesiyle üst üste çizer (renk/etiket kontrolü).
Çıktı: renk_kontrol.png
Kullanım: python renk_kontrol.py [--bolum egitim] [--adet 4]"""
import argparse, random
from pathlib import Path
import cv2
import numpy as np
from ortak import BOS, EKRAN_RENK, SINIFLAR, oku, yaz

# UAVid'in kendi renkleri (BGR), sınıf numarasına göre
SINIF_RENK = np.array([[0, 0, 0], [0, 0, 128], [128, 64, 128], [0, 128, 0],
                       [0, 128, 128], [192, 0, 192], [0, 64, 64]], np.uint8)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--veri", default="veri/hazir")
    a.add_argument("--bolum", default="egitim")
    a.add_argument("--adet", type=int, default=4)
    a.add_argument("--tohum", type=int, default=0)
    a = a.parse_args()
    dosyalar = sorted((Path(a.veri) / a.bolum / "goruntuler").glob("*.png"))
    random.seed(a.tohum)
    secim = random.sample(dosyalar, min(a.adet, len(dosyalar)))
    G, Y = 640, 360
    satirlar = []
    for d in secim:
        g = cv2.resize(oku(d), (G, Y), interpolation=cv2.INTER_AREA)
        m = cv2.resize(oku(d.parent.parent / "maskeler" / d.name, cv2.IMREAD_UNCHANGED), (G, Y),
                       interpolation=cv2.INTER_NEAREST)
        gecerli = m != BOS
        renk = np.zeros_like(g); renk[gecerli] = SINIF_RENK[m[gecerli]]
        guv = np.zeros_like(g); guv[gecerli] = EKRAN_RENK[m[gecerli]]
        ust1 = cv2.addWeighted(g, 0.5, renk, 0.5, 0)
        ust2 = cv2.addWeighted(g, 0.6, guv, 0.4, 0)
        cv2.putText(g, d.stem, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        satirlar.append(np.hstack([g, ust1, ust2]))
    # Lejant
    lej = np.full((40, G * 3, 3), 255, np.uint8)
    x = 10
    for i, ad in enumerate(SINIFLAR):
        cv2.rectangle(lej, (x, 10), (x + 20, 30), SINIF_RENK[i].tolist(), -1)
        cv2.putText(lej, ad, (x + 25, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        x += 40 + 11 * len(ad)
    cv2.putText(lej, "| sutunlar: goruntu, sinif maskesi, guvenli(yesil)/yol(sari)/tehlikeli(kirmizi)",
                (x, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    yaz("renk_kontrol.png", np.vstack([lej] + satirlar))
    print("renk_kontrol.png yazıldı:", [d.stem for d in secim])


if __name__ == "__main__":
    main()
