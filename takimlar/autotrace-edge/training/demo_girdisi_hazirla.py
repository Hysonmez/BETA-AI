#!/usr/bin/env python3
"""Demo videosu için kartta işlenecek girdi videosunu hazırlar (eğitim bilgisayarında çalışır).

Uzak erişim kartlarında kamera olmadığından demo girdisi, eğitimde ve testte kullanılmamış bir dron
videosudur: VisDrone2019-VID (val ya da test-dev) dizisi ya da herhangi bir video dosyası. VisDrone-VID
dizileri sıralı JPEG karelerden oluşur; bu betik kareleri seçer, 1280x720'ye sığdırır ve kartın işleme hızına
yakın kare hızında (varsayılan 6 FPS) tek bir video yazar. Kaynak kare hızı / hedef kare hızı oranında kare
atlandığı için video gerçek hızında akar; kartta `src/canli.py --video demo.mp4 --gercek-zaman` ile işlenir.

Örnekler:
  python3 training/demo_girdisi_hazirla.py VisDrone2019-VID-val/sequences/uav0000086_00000_v --cikti demo.mp4
  python3 training/demo_girdisi_hazirla.py dizi1/ dizi2/ --sure 80 --cikti demo.mp4
  python3 training/demo_girdisi_hazirla.py ham_video.mp4 --baslangic 12 --sure 60 --cikti demo.mp4
  # mp4 kartta açılamazsa aynı kareler klasör olarak da yazılabilir (canli.py --video kareler/):
  python3 training/demo_girdisi_hazirla.py dizi/ --cikti demo.mp4 --kareler demo_kareler

Not: Test seti VisDrone2019-DET test-dev görüntülerinden, eğitim DET train/val'den oluşur; VID dizileri
bunlardan ayrı bir veri setidir. Kişiyi tanımlayabilecek yakın çekim içeren diziler seçilmemelidir.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

GORUNTU_UZANTILARI = (".jpg", ".jpeg", ".png", ".bmp")


def kareleri_oku(kaynak: Path, kaynak_hizi: float | None):
    """(kare hızı, kare üreteci) döndürür. Kaynak: görüntü klasörü (MOT tarzı img1/ dahil) ya da video."""
    if kaynak.is_dir():
        if (kaynak / "img1").is_dir():
            kaynak = kaynak / "img1"
        dosyalar = sorted(p for p in kaynak.iterdir() if p.suffix.lower() in GORUNTU_UZANTILARI)
        if not dosyalar:
            raise SystemExit(f"görüntü bulunamadı: {kaynak}")

        def uret():
            for p in dosyalar:
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img is not None:
                    yield img

        return kaynak_hizi or 30.0, uret()
    cap = cv2.VideoCapture(str(kaynak))
    if not cap.isOpened():
        raise SystemExit(f"video açılamadı: {kaynak}")
    hiz = kaynak_hizi or cap.get(cv2.CAP_PROP_FPS) or 30.0

    def uret():
        while True:
            ok, img = cap.read()
            if not ok:
                break
            yield img
        cap.release()

    return hiz, uret()


def sigdir(img: np.ndarray, gen: int, yuk: int) -> np.ndarray:
    """Oranı koruyarak gen x yuk tuvale sığdırır (kenarlar siyah)."""
    h, w = img.shape[:2]
    oran = min(gen / w, yuk / h)
    yw, yh = max(1, round(w * oran)), max(1, round(h * oran))
    tuval = np.zeros((yuk, gen, 3), dtype=np.uint8)
    x0, y0 = (gen - yw) // 2, (yuk - yh) // 2
    tuval[y0:y0 + yh, x0:x0 + yw] = cv2.resize(img, (yw, yh), interpolation=cv2.INTER_AREA)
    return tuval


def main() -> int:
    ap = argparse.ArgumentParser(description="Demo girdisi videosu hazırlar.")
    ap.add_argument("kaynaklar", nargs="+", type=Path, help="görüntü klasörü (VisDrone-VID dizisi) ya da video")
    ap.add_argument("--cikti", type=Path, default=Path("demo.mp4"))
    ap.add_argument("--kareler", type=Path, help="kareleri ayrıca bu klasöre JPEG olarak yaz")
    ap.add_argument("--fps", type=float, default=6.0, help="çıktı kare hızı (kartın TIDL hızına yakın)")
    ap.add_argument("--kaynak-fps", type=float, help="kaynak kare hızı (klasörde varsayılan 30)")
    ap.add_argument("--baslangic", type=float, default=0.0, help="ilk kaynaktan atlanacak saniye")
    ap.add_argument("--sure", type=float, default=75.0, help="çıktının en uzun süresi, saniye")
    ap.add_argument("--boyut", default="1280x720", help="çıktı boyutu GENxYUK")
    a = ap.parse_args()

    gen, yuk = (int(v) for v in a.boyut.lower().split("x"))
    en_cok = int(round(a.sure * a.fps))
    yazici = cv2.VideoWriter(str(a.cikti), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (gen, yuk))
    if not yazici.isOpened():
        raise SystemExit(f"video yazılamadı: {a.cikti}")
    if a.kareler:
        a.kareler.mkdir(parents=True, exist_ok=True)

    yazilan = 0
    for sira, kaynak in enumerate(a.kaynaklar):
        hiz, kareler = kareleri_oku(kaynak, a.kaynak_fps)
        adim = max(hiz / a.fps, 1.0)
        atla = int(round(a.baslangic * hiz)) if sira == 0 else 0
        sonraki = float(atla)  # seçilecek bir sonraki kaynak karesi (kesirli adımla)
        kaynaktan = 0
        for no, img in enumerate(kareler):
            if yazilan >= en_cok:
                break
            if no < round(sonraki):
                continue
            sonraki += adim
            kare = sigdir(img, gen, yuk)
            yazici.write(kare)
            if a.kareler:
                cv2.imwrite(str(a.kareler / f"{yazilan:05d}.jpg"), kare, [cv2.IMWRITE_JPEG_QUALITY, 92])
            yazilan += 1
            kaynaktan += 1
        print(f"{kaynak}: {hiz:.1f} FPS kaynak, her {adim:.2f} karede bir, {kaynaktan} kare alındı")
        if yazilan >= en_cok:
            break
    yazici.release()

    if yazilan == 0:
        raise SystemExit("hiç kare yazılmadı")
    mb = a.cikti.stat().st_size / 1e6
    print(f"{a.cikti}: {yazilan} kare, {yazilan / a.fps:.1f} sn, {gen}x{yuk}, {a.fps:g} FPS, {mb:.1f} MB")
    if yazilan / a.fps < 30:
        print("UYARI: video 30 saniyeden kısa; demo 30-90 sn olmalı (--dongu ile tekrar oynatılabilir "
              "ama kesintisiz çekim için daha uzun bir dizi ya da birden çok dizi seçin)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
