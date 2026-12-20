#!/usr/bin/env python3
"""
Egitilmis modeli tek bir goruntude ya da bir klasorde dener ve
yan yana karsilastirma kaydeder.  Mac'te calisir, karta gerek yok.

Kuvet testi icin:
    python3 dene.py --ckpt calismalar/augmentasyonlu/en_iyi.pt --girdi kuvet.jpg

Klasor icin:
    python3 dene.py --ckpt calismalar/augmentasyonlu/en_iyi.pt --girdi kuvet_kareleri/
"""
import argparse, glob, os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model import model_kur
from veri import GIRDI, ORT, STD, BORU

UZANTILAR = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG")


def on_isle(yol, boyut):
    im = Image.open(yol).convert("RGB")
    kucuk = im.resize((boyut, boyut), Image.BILINEAR)
    g = np.asarray(kucuk, dtype=np.float32) / 255.0
    x = (g - np.asarray(ORT, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
    return im, kucuk, torch.from_numpy(
        np.ascontiguousarray(x.transpose(2, 0, 1))[None])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--girdi", required=True, help="goruntu ya da klasor")
    ap.add_argument("--cikti", default="deneme_cikti")
    ap.add_argument("--esik", type=float, default=0.5,
                    help="boru olasilik esigi")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = model_kur(2, ck.get("cikti_adimi", 16), on_egitimli=False)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"model: {a.ckpt}  (val_iou={ck.get('val_iou', float('nan')):.4f})\n")

    if os.path.isdir(a.girdi):
        yollar = sorted(sum((glob.glob(os.path.join(a.girdi, u))
                             for u in UZANTILAR), []))
    else:
        yollar = [a.girdi]
    if not yollar:
        raise SystemExit(f"goruntu bulunamadi: {a.girdi}")
    os.makedirs(a.cikti, exist_ok=True)

    for yol in yollar:
        tam, kucuk, x = on_isle(yol, GIRDI)
        with torch.no_grad():
            logit = model(x)
            olasilik = F.softmax(logit, dim=1)[0, BORU].numpy()
        maske = olasilik > a.esik
        oran = maske.mean() * 100.0

        # kirmizi bindirme
        taban = np.asarray(kucuk, dtype=np.float32)
        bindirme = taban.copy()
        bindirme[maske] = bindirme[maske] * 0.45 + np.array([235, 60, 50]) * 0.55

        yanyana = np.concatenate(
            [taban, bindirme, np.stack([olasilik * 255] * 3, axis=-1)], axis=1)
        ad = os.path.splitext(os.path.basename(yol))[0]
        hedef = os.path.join(a.cikti, ad + "_sonuc.png")
        Image.fromarray(yanyana.astype(np.uint8)).save(hedef)

        print(f"{os.path.basename(yol):28s}  boru pikseli %{oran:5.1f}   "
              f"en yuksek olasilik {olasilik.max():.2f}   -> {hedef}")

    print("\nKarsilastirma icin: SubPipe maskelerinde boru ortalama %16 kapliyordu.")
    print("Cikan oran %1'in altindaysa model sahneyi taniyamiyor demektir.")
    print("Cikti goruntusunde soldan saga: orijinal, maske bindirmesi, olasilik haritasi.")


if __name__ == "__main__":
    main()
