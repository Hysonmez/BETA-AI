#!/usr/bin/env python3
"""Görüntülerde plaka ya da yüz arar; bulduklarını test_seti_hazirla.py --bulanik-kutular biçiminde yazar.

Her görüntü için <cikti>/<ad>.txt: "tur xc yc w h" (YOLO biçimi, 0-1), tur 0 = plaka, 1 = yüz.
Kutular tamamen örtmek için genişletilir. Aynı klasöre önce plaka, sonra yüz yazılabilir (--ekle).

  # plaka (Ultralytics YOLO, morsetechlab/yolov11-license-plate-detection, AGPL-3.0)
  python plaka_yuz_bul.py plaka <goruntuler> <cikti> --model license-plate-finetune-v1s.pt
  # yüz (OpenCV Zoo YuNet, MIT; OpenCV >= 4.8)
  python plaka_yuz_bul.py yuz <goruntuler> <cikti> --model face_detection_yunet_2023mar.onnx --ekle
"""
import argparse
from collections import Counter
from pathlib import Path

UZANTILAR = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def yaz(cikti, stem, kutular, w, h, tur, ekle, pay_x, pay_y):
    satirlar = []
    for x1, y1, x2, y2 in kutular:
        bw, bh = x2 - x1, y2 - y1
        x1, x2 = max(0.0, x1 - pay_x * bw), min(float(w), x2 + pay_x * bw)
        y1, y2 = max(0.0, y1 - pay_y * bh), min(float(h), y2 + pay_y * bh)
        satirlar.append(f"{tur} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")
    dosya = cikti / f"{stem}.txt"
    with open(dosya, "a" if ekle else "w", encoding="utf-8") as f:
        f.writelines(satirlar)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tur", choices=["plaka", "yuz"])
    ap.add_argument("goruntuler")
    ap.add_argument("cikti")
    ap.add_argument("--model", required=True)
    ap.add_argument("--guven", type=float, default=None, help="plaka: 0.20, yüz: 0.60")
    ap.add_argument("--imgsz", type=int, default=960, help="plaka sezicisinin giriş boyutu")
    ap.add_argument("--ekle", action="store_true", help="var olan dosyaların sonuna ekle")
    a = ap.parse_args()

    import cv2

    goruntuler = sorted(p for p in Path(a.goruntuler).iterdir() if p.suffix.lower() in UZANTILAR)
    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    sayac, bos = Counter(), 0

    if a.tur == "plaka":
        from ultralytics import YOLO

        model = YOLO(a.model)
        guven = 0.20 if a.guven is None else a.guven
        for p in goruntuler:
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            r = model.predict(img, imgsz=a.imgsz, conf=guven, iou=0.5, verbose=False)[0]
            kutular = r.boxes.xyxy.cpu().numpy().tolist() if len(r.boxes) else []
            yaz(cikti, p.stem, kutular, w, h, 0, a.ekle, 0.12, 0.30)
            sayac[min(len(kutular), 5)] += 1
            bos += not kutular
    else:
        guven = 0.60 if a.guven is None else a.guven
        det = cv2.FaceDetectorYN.create(a.model, "", (320, 320), guven, 0.3, 5000)
        for p in goruntuler:
            img = cv2.imread(str(p))
            h, w = img.shape[:2]
            det.setInputSize((w, h))
            _, yuzler = det.detect(img)
            kutular = [] if yuzler is None else [(f[0], f[1], f[0] + f[2], f[1] + f[3]) for f in yuzler]
            yaz(cikti, p.stem, kutular, w, h, 1, a.ekle, 0.25, 0.25)
            sayac[min(len(kutular), 5)] += 1
            bos += not kutular
    print(f"{a.tur}: {len(goruntuler)} görüntü, bulunan kutu sayısına göre görüntü dağılımı "
          f"(5 = 5+): {dict(sorted(sayac.items()))}")


if __name__ == "__main__":
    main()
