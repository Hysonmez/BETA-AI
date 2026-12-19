"""Eğitim ve doğrulama karelerini bulanıksız asıllarıyla değiştirir. Test adaylarına dokunmaz.

Kullanım: python asil_kareler.py /content/sonuc
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np

from veri_hazirla import oku, ozet, piksel, yaz, yollar


def degistir(kok, r):
    veri = piksel(r)
    if hashlib.sha256(veri).hexdigest() != r["kaynak_sha256"]:
        raise ValueError(f"Kaynak değişmiş {r['ad']}")
    im = cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    im = np.ascontiguousarray(np.rot90(im, r["aci"]//90))
    s = 960/max(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    yol = yollar(kok, r["split"], r["ad"])[0]
    if not cv2.imwrite(str(yol), im, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise IOError(f"Yazılamadı {yol}")
    r["sha256"] = ozet(yol)


def main():
    cv2.setNumThreads(1)
    kok = Path(sys.argv[1])
    kayit = oku(kok / "manifest.json")
    secili = [r for r in kayit if r["split"] in ("train", "val")]
    with ThreadPoolExecutor(24) as havuz:
        for i, _ in enumerate(havuz.map(lambda r: degistir(kok, r), secili), 1):
            if i % 1000 == 0:
                print(f"{i}/{len(secili)}", flush=True)
    yaz(kok / "manifest.json", kayit)
    print("Asıl kareler hazır", flush=True)


if __name__ == "__main__":
    main()
