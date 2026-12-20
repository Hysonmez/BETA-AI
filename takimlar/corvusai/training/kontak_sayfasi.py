#!/usr/bin/env python3
"""test-seti/goruntuler içindeki görüntüleri 10x10 küçük resim ızgaralarına (kontak sayfası)
dizer. Kişisel veri (tanınabilir yüz, plaka vb.) kontrolü için hızlı göz atmayı sağlar.

Kullanım:
    python3 kontak_sayfasi.py --goruntuler test-seti/goruntuler --cikti kontrol/
Her sayfada 100 görüntü vardır; her küçük resmin altında sıra numarası ve dosya adı yazar.
"""
import argparse
import os

import cv2
import numpy as np

GEN, YUK, YAZI = 192, 144, 18
SUTUN, SATIR = 10, 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goruntuler", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--liste", default=None, help="yalnızca bu dosyada adı geçen görüntüler (satır başına bir ad)")
    args = ap.parse_args()

    adlar = sorted(a for a in os.listdir(args.goruntuler) if a.lower().endswith((".jpg", ".jpeg", ".png")))
    if args.liste:
        with open(args.liste, encoding="utf-8") as f:
            istenen = {s.strip() for s in f if s.strip()}
        adlar = [a for a in adlar if os.path.splitext(a)[0] in istenen]
    os.makedirs(args.cikti, exist_ok=True)
    sayfa_boyu = SUTUN * SATIR
    for s in range(0, len(adlar), sayfa_boyu):
        tuval = np.full((SATIR * (YUK + YAZI), SUTUN * GEN, 3), 255, np.uint8)
        for i, ad in enumerate(adlar[s:s + sayfa_boyu]):
            img = cv2.imread(os.path.join(args.goruntuler, ad))
            r, c = divmod(i, SUTUN)
            y, x = r * (YUK + YAZI), c * GEN
            if img is not None:
                h, w = img.shape[:2]
                o = min(GEN / w, YUK / h)
                kucuk = cv2.resize(img, (int(w * o), int(h * o)), interpolation=cv2.INTER_AREA)
                kh, kw = kucuk.shape[:2]
                tuval[y + (YUK - kh) // 2:y + (YUK - kh) // 2 + kh, x + (GEN - kw) // 2:x + (GEN - kw) // 2 + kw] = kucuk
            cv2.putText(tuval, f"{s + i + 1} {os.path.splitext(ad)[0]}", (x + 3, y + YUK + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.rectangle(tuval, (x, y), (x + GEN - 1, y + YUK + YAZI - 1), (200, 200, 200), 1)
        yol = os.path.join(args.cikti, f"sayfa_{s // sayfa_boyu + 1}.jpg")
        cv2.imwrite(yol, tuval, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(yol)


if __name__ == "__main__":
    main()
