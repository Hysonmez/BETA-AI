"""Eğitimde kullanılmayan test bölümünden yarışma biçiminde test-seti/ üretir.

Biçim (docs.t3gemstone.org > Test Seti Biçimleri > Nesne tespiti):
  test-seti/siniflar.txt, test-seti/goruntuler/ornek_001.jpg, test-seti/etiketler/ornek_001.txt
Sınıf dengesi için drone ve bird içeren görüntülerden eşit sayıda seçilir.

Kullanım: python3 test_seti_hazirla.py --kaynak /content/veri/test --cikis ../test-seti --sayi 300
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", required=True, help="images/ ve labels/ içeren test bölümü")
    ap.add_argument("--cikis", required=True)
    ap.add_argument("--sayi", type=int, default=300)
    ap.add_argument("--siniflar", default="drone,bird")
    ap.add_argument("--maks-kenar", type=int, default=1280, help="büyük görüntüleri küçült")
    a = ap.parse_args()
    kaynak, cikis = Path(a.kaynak), Path(a.cikis)
    siniflar = a.siniflar.split(",")

    gruplar = {i: [] for i in range(len(siniflar))}
    bos = []
    for img in sorted((kaynak / "images").iterdir()):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        lbl = kaynak / "labels" / (img.stem + ".txt")
        satirlar = [s for s in lbl.read_text().splitlines() if s.strip()] if lbl.exists() else []
        if not satirlar:
            bos.append((img, []))
            continue
        c = int(satirlar[0].split()[0])
        gruplar.setdefault(c, []).append((img, satirlar))

    rnd = random.Random(42)
    secim = []
    pay = a.sayi // len(siniflar)
    for c, liste in gruplar.items():
        rnd.shuffle(liste)
        secim += liste[:pay]
        print(f"  {siniflar[c] if c < len(siniflar) else c}: {min(pay, len(liste))}/{len(liste)}")
    kalan = a.sayi - len(secim)
    if kalan > 0:
        havuz = [x for c in gruplar for x in gruplar[c][pay:]] + bos
        rnd.shuffle(havuz)
        secim += havuz[:kalan]
    rnd.shuffle(secim)

    shutil.rmtree(cikis / "goruntuler", ignore_errors=True)
    shutil.rmtree(cikis / "etiketler", ignore_errors=True)
    (cikis / "goruntuler").mkdir(parents=True)
    (cikis / "etiketler").mkdir(parents=True)
    for i, (img, satirlar) in enumerate(secim, 1):
        ad = f"ornek_{i:03d}"
        im = cv2.imread(str(img))
        h, w = im.shape[:2]
        if max(h, w) > a.maks_kenar:  # YOLO etiketleri normalize olduğu için değişmez
            r = a.maks_kenar / max(h, w)
            im = cv2.resize(im, (int(w * r), int(h * r)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(cikis / "goruntuler" / f"{ad}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (cikis / "etiketler" / f"{ad}.txt").write_text("\n".join(satirlar) + ("\n" if satirlar else ""),
                                                       encoding="utf-8")
    (cikis / "siniflar.txt").write_text("\n".join(siniflar) + "\n", encoding="utf-8")
    boyut = sum(f.stat().st_size for f in (cikis / "goruntuler").iterdir())
    print(f"test-seti: {len(secim)} örnek, {boyut / 1e6:.1f} MB -> {cikis}")


if __name__ == "__main__":
    main()
