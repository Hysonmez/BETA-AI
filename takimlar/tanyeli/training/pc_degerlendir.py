"""Modeli egitimde kullanilmayan test bolumunde olcer (karttaki giris: 384x640).
  python degerlendir.py SET_KLASORU MODEL.pt [MODEL2.pt ...] [--bolum test]
IHA'li resimlerde kac IHA bulundu, IHA'siz resimlerin kacinda yanlis alarm verildi."""
import argparse
import glob
import os

import torch
from ultralytics import YOLO


def iou(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0])); y = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = x * y
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def olc(model, kok, bolum):
    iha, bos = [], []
    for r in model.predict(f"{kok}/{bolum}/images", imgsz=(384, 640), conf=0.05, iou=0.5, device=0, stream=True, verbose=False, half=True):
        p = [(*k, s) for k, s in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist())]
        ad = os.path.splitext(os.path.basename(r.path))[0]
        if ad.startswith("bos_"):
            bos.append(max([c[4] for c in p], default=0)); continue
        g = [list(map(float, s.split()[1:])) for s in open(f"{kok}/{bolum}/labels/{ad}.txt")]
        iha.append(([(x - w / 2, y - h / 2, x + w / 2, y + h / 2) for x, y, w, h in g], p))
    top = sum(len(g) for g, _ in iha)
    for e in (.15, .2, .25, .3, .35, .4, .5, .6, .7):
        bul = yan = 0
        for g, p in iha:
            p = sorted((c for c in p if c[4] >= e), key=lambda c: -c[4]); kalan = list(g)
            for c in p:
                j = max(range(len(kalan)), key=lambda i: iou(kalan[i], c), default=None)
                if j is not None and iou(kalan[j], c) >= .5: kalan.pop(j); bul += 1
                else: yan += 1
        a = sum(s >= e for s in bos)
        print(f"  esik {e:.2f}: bulunan IHA {bul}/{top} (%{100 * bul / top:.1f}) | IHA'li resimde fazladan kutu {yan} | IHA'siz resimde yanlis alarm {a}/{len(bos)} (%{100 * a / len(bos):.1f})")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("kok"); a.add_argument("modeller", nargs="+"); a.add_argument("--bolum", default="test")
    a = a.parse_args()
    for y in a.modeller:
        print(y); olc(YOLO(y), a.kok, a.bolum); torch.cuda.empty_cache()
