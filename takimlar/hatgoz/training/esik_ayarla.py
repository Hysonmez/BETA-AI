#!/usr/bin/env python3
"""
Boru olasilik esigini DOGRULAMA setinde tarar.  Test setine dokunmaz,
cunku esigi test uzerinde secmek sonucu sisirmek olur.

  python3 esik_ayarla.py --ckpt calismalar/augmentasyonlu/en_iyi.pt \
                         --veri /yol/SubPipe/.../segmentation
"""
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model import model_kur
from veri import GIRDI, ORT, STD, BORU, ciftleri_bul, zamansal_bol, maske_oku

ESIKLER = [0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]


def on_isle(yol):
    im = Image.open(yol).convert("RGB").resize((GIRDI, GIRDI), Image.BILINEAR)
    g = np.asarray(im, dtype=np.float32) / 255.0
    x = (g - np.asarray(ORT, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))[None])


def maske_512(yol):
    a = maske_oku(yol)
    if a.shape != (GIRDI, GIRDI):
        a = np.array(Image.fromarray(a).resize((GIRDI, GIRDI), Image.NEAREST))
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--veri", required=True, help="SubPipe segmentation klasoru")
    ap.add_argument("--tampon", type=int, default=20)
    a = ap.parse_args()

    aygit = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = model_kur(2, ck.get("cikti_adimi", 16), on_egitimli=False)
    m.load_state_dict(ck["model"]); m.eval().to(aygit)

    ciftler = ciftleri_bul(a.veri)
    if not ciftler:
        raise SystemExit(
            f"'{a.veri}' icinde *_label.png bulunamadi.\n"
            "  --veri egitimde kullandigin SubPipe segmentation klasoru olmali.")
    bol = zamansal_bol(ciftler, tampon=a.tampon)
    dogrulama = bol["dogrulama"]
    if not dogrulama:
        raise SystemExit("dogrulama bolumu bos.")
    print(f"toplam {len(ciftler)} cift   ->   dogrulama {len(dogrulama)} kare "
          f"(test setine dokunulmadi)\n")

    kesisim = np.zeros(len(ESIKLER), dtype=np.int64)
    birlesim = np.zeros(len(ESIKLER), dtype=np.int64)
    alan = np.zeros(len(ESIKLER), dtype=np.float64)
    gercek_alan = 0.0

    for _, ip, lp in dogrulama:
        with torch.no_grad():
            p = F.softmax(m(on_isle(ip).to(aygit)), dim=1)[0, BORU]
        p = p.to("cpu").numpy()
        g = maske_512(lp) == BORU
        gercek_alan += g.mean() * 100.0
        for i, e in enumerate(ESIKLER):
            t = p > e
            kesisim[i] += int((t & g).sum())
            birlesim[i] += int((t | g).sum())
            alan[i] += t.mean() * 100.0

    n = len(dogrulama)
    iou = kesisim / np.maximum(birlesim, 1)
    en_iyi = int(iou.argmax())

    print(f"{'esik':>6}{'IoU':>10}{'tahmin alan %':>16}")
    print("-" * 32)
    for i, e in enumerate(ESIKLER):
        im = " <-- en iyi" if i == en_iyi else ""
        print(f"{e:6.2f}{iou[i]:10.4f}{alan[i]/n:16.2f}{im}")
    print(f"\ngercek boru alani ortalama {gercek_alan/n:.2f} %")
    print(f"\nSECILEN ESIK: {ESIKLER[en_iyi]:.2f}   dogrulama IoU {iou[en_iyi]:.4f}")
    print(f"0.50'ye gore kazanc: {iou[en_iyi] - iou[ESIKLER.index(0.50)]:+.4f}")
    print("\nBu esigi kartta kartta.py ve degerlendir.py icinde kullan.")


if __name__ == "__main__":
    main()
