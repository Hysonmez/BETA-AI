#!/usr/bin/env python3
"""
Float32 modeli test setinde koşturup TOPLU IoU hesaplar.
Karttaki INT8 sonucuyla elmayla elma karsilastirmasi icin.

  python3 test_iou.py --ckpt calismalar/augmentasyonlu/en_iyi.pt \
                      --test test-seti
"""
import argparse, glob, os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model import model_kur
from veri import GIRDI, ORT, STD, BORU

UZANTILAR = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG")


def on_isle(yol):
    im = Image.open(yol).convert("RGB").resize((GIRDI, GIRDI), Image.BILINEAR)
    g = np.asarray(im, dtype=np.float32) / 255.0
    x = (g - np.asarray(ORT, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))[None])


def maske_oku(yol):
    im = Image.open(yol)
    a = np.array(im if im.mode in ("P", "L") else im.convert("L"), dtype=np.uint8)
    if a.shape != (GIRDI, GIRDI):
        a = np.array(Image.fromarray(a).resize((GIRDI, GIRDI), Image.NEAREST))
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test", default="test-seti")
    ap.add_argument("--kare", type=int, default=0, help="0 = hepsi")
    a = ap.parse_args()

    aygit = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = model_kur(2, ck.get("cikti_adimi", 16), on_egitimli=False)
    m.load_state_dict(ck["model"]); m.eval().to(aygit)
    print(f"model: {a.ckpt}   kayitli val_iou={ck.get('val_iou', float('nan')):.4f}")
    print(f"aygit: {aygit}\n")

    gy = os.path.join(a.test, "goruntuler")
    my = os.path.join(a.test, "maskeler")
    yollar = sorted(sum((glob.glob(os.path.join(gy, u)) for u in UZANTILAR), []))
    if a.kare:
        yollar = yollar[: a.kare]
    if not yollar:
        raise SystemExit(f"goruntu yok: {gy}")

    kesisim = birlesim = 0
    tekil, oranlar = [], []
    for y in yollar:
        kok = os.path.splitext(os.path.basename(y))[0]
        mp = os.path.join(my, kok + ".png")
        if not os.path.exists(mp):
            raise SystemExit(f"maske yok: {mp}")
        with torch.no_grad():
            cikti = m(on_isle(y).to(aygit))
        tahmin = cikti[0].argmax(dim=0).to("cpu").numpy().astype(np.uint8)
        gercek = maske_oku(mp)
        k = int(((tahmin == BORU) & (gercek == BORU)).sum())
        b = int(((tahmin == BORU) | (gercek == BORU)).sum())
        kesisim += k; birlesim += b
        tekil.append((k / b if b else 1.0, kok))
        oranlar.append((tahmin == BORU).mean() * 100.0)

    print(f"kare sayisi            {len(yollar)}")
    print(f"boru pikseli ortalama  {np.mean(oranlar):.2f} %")
    print(f"TOPLU IoU              {kesisim / birlesim:.4f}   "
          f"({kesisim} / {birlesim} piksel)")

    tekil.sort()
    print("\nen kotu 5 kare:")
    for v, ad in tekil[:5]:
        print(f"  {ad:16s} IoU {v:.4f}")
    print("en iyi 5 kare:")
    for v, ad in tekil[-5:][::-1]:
        print(f"  {ad:16s} IoU {v:.4f}")


if __name__ == "__main__":
    main()
