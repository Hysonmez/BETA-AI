#!/usr/bin/env python3
"""
Tum standart bolutleme metriklerini ve son isleme kazanclarini olcer.

Esik ve en kucuk bilesen boyutu DOGRULAMA setinde secilir, teste
oldugu gibi uygulanir.  --bol ile hangi bolumde olctugunu sec.

  python3 olcum.py --ckpt ... --veri <Segmentation> --bol dogrulama --tara
  python3 olcum.py --ckpt ... --veri <Segmentation> --bol test \
                   --esik 0.60 --min-bilesen 1500
"""
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model import model_kur
from veri import GIRDI, ORT, STD, BORU, ciftleri_bul, zamansal_bol, maske_oku

try:
    from scipy import ndimage
    BILESEN_VAR = True
except ImportError:
    BILESEN_VAR = False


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


def kucukleri_at(maske, en_az):
    """Hat tek ve surekli bir yapidir; kucuk kopuk lekeler boru olamaz."""
    if en_az <= 0 or not BILESEN_VAR or not maske.any():
        return maske
    etiket, n = ndimage.label(maske)
    if n == 0:
        return maske
    boyut = np.bincount(etiket.ravel())
    boyut[0] = 0
    tut = np.zeros(boyut.shape, dtype=bool)
    tut[boyut >= en_az] = True
    return tut[etiket]


def olasiliklari_topla(m, aygit, ciftler):
    for _, ip, lp in ciftler:
        with torch.no_grad():
            p = F.softmax(m(on_isle(ip).to(aygit)), dim=1)[0, BORU]
        yield p.to("cpu").numpy(), maske_512(lp) == BORU


def metrikler(tahminler):
    """tahminler: (tahmin_bool, gercek_bool) listesi -> metrik sozlugu."""
    bk = bb = ak = ab = 0
    dogru = toplam = 0
    for t, g in tahminler:
        bk += int((t & g).sum());        bb += int((t | g).sum())
        ak += int((~t & ~g).sum());      ab += int((~t | ~g).sum())
        dogru += int((t == g).sum());    toplam += t.size
    boru = bk / bb if bb else 1.0
    arka = ak / ab if ab else 1.0
    return {
        "boru_IoU": boru,
        "arka_plan_IoU": arka,
        "mIoU": (boru + arka) / 2.0,
        "boru_Dice": 2 * bk / (bb + bk) if (bb + bk) else 1.0,
        "piksel_dogrulugu": dogru / toplam,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--veri", required=True)
    ap.add_argument("--bol", default="test",
                    choices=("egitim", "dogrulama", "test"))
    ap.add_argument("--tampon", type=int, default=20)
    ap.add_argument("--esik", type=float, default=0.50)
    ap.add_argument("--min-bilesen", type=int, default=0)
    ap.add_argument("--tara", action="store_true",
                    help="esik ve bilesen boyutunu birlikte tara")
    a = ap.parse_args()

    aygit = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = model_kur(2, ck.get("cikti_adimi", 16), on_egitimli=False)
    m.load_state_dict(ck["model"]); m.eval().to(aygit)

    ciftler = ciftleri_bul(a.veri)
    if not ciftler:
        raise SystemExit(f"'{a.veri}' icinde *_label.png yok.")
    bolum = zamansal_bol(ciftler, tampon=a.tampon)[a.bol]
    print(f"bolum: {a.bol}   {len(bolum)} kare\n")

    if a.tara and not BILESEN_VAR:
        print("NOT: scipy yok, bilesen filtresi atlaniyor, sadece esik taraniyor.")
        print("     Filtreyi de denemek icin: "
              "pip3 install --break-system-packages scipy\n")

    # olasiliklari bir kez hesapla, bellekte tut
    veri = list(olasiliklari_topla(m, aygit, bolum))

    if a.tara:
        print(f"{'esik':>6}{'min bilesen':>13}{'boru IoU':>11}{'mIoU':>9}"
              f"{'alan %':>9}")
        print("-" * 48)
        en_iyi = (None, -1.0)
        bilesenler = (0, 500, 1500, 4000, 10000) if BILESEN_VAR else (0,)
        for e in (0.40, 0.50, 0.60, 0.70, 0.80):
            for mb in bilesenler:
                tahminler, alan = [], 0.0
                for p, g in veri:
                    t = kucukleri_at(p > e, mb)
                    tahminler.append((t, g)); alan += t.mean() * 100.0
                s = metrikler(tahminler)
                print(f"{e:6.2f}{mb:13d}{s['boru_IoU']:11.4f}"
                      f"{s['mIoU']:9.4f}{alan/len(veri):9.2f}")
                if s["boru_IoU"] > en_iyi[1]:
                    en_iyi = ((e, mb), s["boru_IoU"])
        print(f"\nEN IYI: esik={en_iyi[0][0]:.2f}  min_bilesen={en_iyi[0][1]}"
              f"  boru IoU {en_iyi[1]:.4f}")
        print("Bu iki degeri test bolumunde oldugu gibi kullan, yeniden arama.")
        return

    gercek = sum(g.mean() * 100.0 for _, g in veri) / len(veri)
    tahminler, alan = [], 0.0
    for p, g in veri:
        t = kucukleri_at(p > a.esik, a.min_bilesen) if BILESEN_VAR else p > a.esik
        tahminler.append((t, g)); alan += t.mean() * 100.0
    s = metrikler(tahminler)

    print(f"esik {a.esik:.2f}   min bilesen {a.min_bilesen}")
    print(f"tahmin alan %{alan/len(veri):.2f}   gercek alan %{gercek:.2f}\n")
    for k, v in s.items():
        print(f"  {k:20s} {v:.4f}")
    print("\nmIoU sinif IoU'larinin ortalamasi, semantik bolutlemede alan")
    print("standardi.  Raporlarken boru_IoU'yu da yaninda ver.")


if __name__ == "__main__":
    main()
