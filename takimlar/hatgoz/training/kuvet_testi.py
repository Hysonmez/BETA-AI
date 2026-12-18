#!/usr/bin/env python3
"""
Kuvet (alan disi) karelerinde modeli toplu dener ve tek bir tablo uretir.
Iki kontrol noktasi verilirse augmentasyonlu / augmentasyonsuz karsilastirir,
yani ablasyonun gorsel kaniti da ayni kosuda cikar.

Kullanim:
  python3 kuvet_testi.py --ckpt calismalar/augmentasyonlu/en_iyi.pt \
                         --girdi kuvet_kareleri/

  python3 kuvet_testi.py --ckpt calismalar/augmentasyonlu/en_iyi.pt \
                         --ckpt2 calismalar/augmentasyonsuz/en_iyi.pt \
                         --girdi kuvet_kareleri/
"""
import argparse, glob, os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model import model_kur
from veri import GIRDI, ORT, STD, BORU

UZANTILAR = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG", "*.JPEG")
PANEL = 300          # tablodaki her karenin kenari
SUTUN = 5            # tabloda yan yana kac kare
SUBPIPE_ORAN = 16.0  # egitim setinde boru pikseli ortalamasi


def ckpt_yukle(yol):
    ck = torch.load(yol, map_location="cpu", weights_only=False)
    m = model_kur(2, ck.get("cikti_adimi", 16), on_egitimli=False)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, float(ck.get("val_iou", float("nan")))


def on_isle(yol):
    im = Image.open(yol).convert("RGB").resize((GIRDI, GIRDI), Image.BILINEAR)
    g = np.asarray(im, dtype=np.float32) / 255.0
    x = (g - np.asarray(ORT, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
    return im, torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))[None])


def bindir(kucuk, maske):
    t = np.asarray(kucuk, dtype=np.float32).copy()
    t[maske] = t[maske] * 0.45 + np.array([235, 60, 50], dtype=np.float32) * 0.55
    return Image.fromarray(t.astype(np.uint8))


def tablo_yaz(gorseller, etiketler, hedef):
    n = len(gorseller)
    satir = (n + SUTUN - 1) // SUTUN
    tuval = Image.new("RGB", (SUTUN * PANEL, satir * PANEL), (29, 32, 33))
    for i, g in enumerate(gorseller):
        tuval.paste(g.resize((PANEL, PANEL), Image.BILINEAR),
                    ((i % SUTUN) * PANEL, (i // SUTUN) * PANEL))
    tuval.save(hedef, quality=88)
    return hedef


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="asil model (augmentasyonlu)")
    ap.add_argument("--ckpt2", default=None, help="karsilastirma (augmentasyonsuz)")
    ap.add_argument("--girdi", required=True, help="kuvet kareleri klasoru")
    ap.add_argument("--cikti", default="kuvet_sonuc")
    ap.add_argument("--esik", type=float, default=0.5)
    a = ap.parse_args()

    yollar = sorted(sum((glob.glob(os.path.join(a.girdi, u)) for u in UZANTILAR), []))
    if not yollar:
        raise SystemExit(f"goruntu bulunamadi: {a.girdi}")
    os.makedirs(a.cikti, exist_ok=True)

    modeller = [("A", *ckpt_yukle(a.ckpt))]
    if a.ckpt2:
        modeller.append(("B", *ckpt_yukle(a.ckpt2)))
    for ad, _, iou in modeller:
        kaynak = a.ckpt if ad == "A" else a.ckpt2
        print(f"{ad}: {kaynak}   val_iou={iou:.4f}")
    print()

    basliklar = [ad for ad, _, _ in modeller]
    print(f"{'kare':34s}" + "".join(f"{'%'+b:>10s}" for b in basliklar)
          + "".join(f"{'maxp'+b:>10s}" for b in basliklar))
    print("-" * (34 + 20 * len(modeller)))

    paneller = {ad: [] for ad in basliklar}
    oranlar = {ad: [] for ad in basliklar}

    for yol in yollar:
        kucuk, x = on_isle(yol)
        satir, maxp = [], []
        for ad, m, _ in modeller:
            with torch.no_grad():
                p = F.softmax(m(x), dim=1)[0, BORU].numpy()
            maske = p > a.esik
            oran = float(maske.mean() * 100.0)
            oranlar[ad].append(oran)
            paneller[ad].append(bindir(kucuk, maske))
            satir.append(oran)
            maxp.append(float(p.max()))
        print(f"{os.path.basename(yol):34s}"
              + "".join(f"{v:10.1f}" for v in satir)
              + "".join(f"{v:10.2f}" for v in maxp))

    print()
    for ad in basliklar:
        d = np.asarray(oranlar[ad])
        bos = int((d < 1.0).sum())
        print(f"{ad}: ortalama %{d.mean():5.1f}   en dusuk %{d.min():5.1f}   "
              f"en yuksek %{d.max():5.1f}   %1 altinda {bos}/{len(d)} kare")
    print(f"\nEgitim setinde (SubPipe) boru pikseli ortalamasi %{SUBPIPE_ORAN:.0f}.")
    print("Kuvet oranlari %5 ile %30 arasindaysa model hortumu buluyor.")
    print("%1 altindaysa goremiyor, %50 ustundeyse arka plana da boru diyor.")

    for ad in basliklar:
        h = tablo_yaz(paneller[ad], None, os.path.join(a.cikti, f"tablo_{ad}.jpg"))
        print(f"tablo: {h}")


if __name__ == "__main__":
    main()
