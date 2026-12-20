#!/usr/bin/env python3
"""VisDrone2019-DET test-dev bölümünden yarışma test setini üretir (YOLO biçimi, tek sınıf: insan).

Test-dev görüntüleri eğitimde (train) ve doğrulamada (val) kullanılmaz; ayrım VisDrone'un
resmî bölmelerine dayanır. Seçim sabit tohumla rastgele yapılır, yeniden üretilebilir.

Kullanım:
  python3 training/test_seti_hazirla.py --visdrone ~/veri/VisDrone2019-DET-test-dev \
      --cikti test-seti --sayi 150 --tohum 2026

Çıktı (Test Seti Biçimleri, nesne tespiti):
  test-seti/siniflar.txt          "insan"
  test-seti/goruntuler/*.jpg      en uzun kenar <= --azami-kenar, yok sayılan bölgeler gri
  test-seti/etiketler/*.txt       "0 cx cy w h" (0-1 normalize), insansız görüntüde boş dosya
"""
from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visdrone_ortak import bolgeleri_ort, bolme_klasorleri, ek_aciklama_oku  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--visdrone", type=Path, required=True, help="VisDrone2019-DET-test-dev klasörü")
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--sayi", type=int, default=150)
    ap.add_argument("--tohum", type=int, default=2026)
    ap.add_argument("--azami-kenar", type=int, default=1280)
    ap.add_argument("--en-az-insan", type=int, default=1, help="seçilecek görüntüde en az insan sayısı")
    ap.add_argument("--kalite", type=int, default=90)
    a = ap.parse_args()

    goruntu_dizini, aciklama_dizini = bolme_klasorleri(a.visdrone)
    adaylar = []
    for g in sorted(goruntu_dizini.glob("*.jpg")):
        insanlar, _ = ek_aciklama_oku(aciklama_dizini / (g.stem + ".txt"))
        if len(insanlar) >= a.en_az_insan:
            adaylar.append(g)
    if len(adaylar) < a.sayi:
        raise SystemExit(f"yeterli aday yok: {len(adaylar)} < {a.sayi}")
    secilen = sorted(random.Random(a.tohum).sample(adaylar, a.sayi))

    (a.cikti / "goruntuler").mkdir(parents=True, exist_ok=True)
    (a.cikti / "etiketler").mkdir(parents=True, exist_ok=True)
    (a.cikti / "siniflar.txt").write_text("insan\n", encoding="utf-8")
    toplam = 0
    with open(a.cikti / "kaynak_listesi.txt", "w", encoding="utf-8") as liste:
        for g in secilen:
            insanlar, yok_say = ek_aciklama_oku(aciklama_dizini / (g.stem + ".txt"))
            img = bolgeleri_ort(cv2.imread(str(g)), yok_say)
            h, w = img.shape[:2]
            oran = min(1.0, a.azami_kenar / max(h, w))
            if oran < 1.0:
                img = cv2.resize(img, (round(w * oran), round(h * oran)), interpolation=cv2.INTER_AREA)
            ad = re.sub(r"[^a-z0-9_-]", "_", g.stem.lower())
            cv2.imwrite(str(a.cikti / "goruntuler" / f"{ad}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, a.kalite])
            satirlar = []
            for x, y, bw, bh in insanlar:
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(w, x + bw), min(h, y + bh)
                if x2 <= x1 or y2 <= y1:
                    continue
                satirlar.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            (a.cikti / "etiketler" / f"{ad}.txt").write_text("\n".join(satirlar) + ("\n" if satirlar else ""), encoding="utf-8")
            liste.write(f"{ad}.jpg <- {g.name} ({len(satirlar)} insan)\n")
            toplam += len(satirlar)
    print(f"{len(secilen)} görüntü, {toplam} insan kutusu -> {a.cikti}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
