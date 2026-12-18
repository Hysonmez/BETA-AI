#!/usr/bin/env python3
"""
SubPipe bolutleme veri okuyucusu ve zaman sirali bolme.

ONEMLI: ON ISLEME SOZLESMESI
Asagidaki ORT ve STD degerleri egitimde ne kullaniliyorsa, kartta
cikarim yapilirken de BIREBIR ayni olmalidir.  Farkli olursa model
hata vermez, sadece maskeler sacmalar ve IoU yerlerde surunur.
Kartta calisan degerlendir.py bu dosyadan okumali ya da ayni sabitleri
kullanmalidir.
"""
import glob, os, random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# --------------------------------------------------------------- sozlesme
GIRDI = 512                      # modelin girdi boyutu (kare)
ORT = (0.485, 0.456, 0.406)      # ImageNet, omurga oradan on egitimli
STD = (0.229, 0.224, 0.225)
SINIFLAR = ("arka_plan", "boru")
BORU = 1

UZANTILAR = (".jpg", ".png", ".jpeg", ".JPG", ".PNG", ".JPEG")


def ciftleri_bul(seg_klasor):
    """(zaman, goruntu_yolu, maske_yolu) listesi, zamana gore sirali."""
    cift = []
    for lp in sorted(glob.glob(os.path.join(seg_klasor, "*_label.png"))):
        kok = lp[: -len("_label.png")]
        ip = next((kok + u for u in UZANTILAR if os.path.exists(kok + u)), None)
        if ip is None:
            continue
        try:
            t = float(os.path.basename(kok))
        except ValueError:
            t = len(cift)
        cift.append((t, ip, lp))
    cift.sort(key=lambda x: x[0])
    return cift


def maske_oku(yol):
    """Tek kanalli sinif indeksi dizisi dondurur (0 / 1)."""
    im = Image.open(yol)
    if im.mode == "P":
        a = np.array(im, dtype=np.uint8)          # palet indeksi = sinif no
    elif im.mode == "L":
        a = np.array(im, dtype=np.uint8)
    else:
        r = np.array(im.convert("RGB"))
        # SubPipe maskelerinde boru (128,0,0)
        a = ((r[..., 0] > 64) & (r[..., 1] < 64) & (r[..., 2] < 64)).astype(np.uint8)
    a[a > 1] = 1
    return a


def zamansal_bol(ciftler, egitim=0.65, dogrulama=0.15, tampon=20):
    """
    Zamana gore boler ve her SINIRA tampon kadar kare atar.

    SubPipe kesintisiz tek bir dalis: ardisik kareler 0.83 sn arayla ve
    birbirine cok benziyor.  Tampon olmazsa egitim setinin son karesi ile
    dogrulama setinin ilk karesi neredeyse ayni olur, skor yalan cikar.
    Iki sinir var, yani toplam 2*tampon kare hicbir sette kullanilmaz.
    """
    n = len(ciftler)
    i1 = int(n * egitim)
    i2 = int(n * (egitim + dogrulama))

    tr = ciftler[:i1]
    va = ciftler[min(i1 + tampon, n):max(min(i1 + tampon, n), i2)]
    te = ciftler[min(i2 + tampon, n):]

    bol = {"egitim": tr, "dogrulama": va, "test": te,
           "atilan": n - len(tr) - len(va) - len(te)}
    for ad in ("egitim", "dogrulama", "test"):
        if not bol[ad]:
            print(f"UYARI: '{ad}' bolumu bos. {n} kare icin tampon={tampon} "
                  f"fazla buyuk ya da oranlar uygun degil.")
    return bol


class SubPipe(Dataset):
    def __init__(self, ciftler, augment=None, boyut=GIRDI):
        self.ciftler = ciftler
        self.augment = augment
        self.boyut = boyut

    def __len__(self):
        return len(self.ciftler)

    def __getitem__(self, i):
        _, ip, lp = self.ciftler[i]
        img = Image.open(ip).convert("RGB")
        msk = Image.fromarray(maske_oku(lp))

        # once kucult, augmentasyon kucuk goruntude cok daha hizli
        img = img.resize((self.boyut, self.boyut), Image.BILINEAR)
        msk = msk.resize((self.boyut, self.boyut), Image.NEAREST)

        g = np.asarray(img, dtype=np.float32) / 255.0
        m = np.asarray(msk, dtype=np.int64)

        if self.augment is not None:
            g, m = self.augment(g, m)

        g = (g - np.asarray(ORT, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
        g = np.ascontiguousarray(g.transpose(2, 0, 1))
        return torch.from_numpy(g), torch.from_numpy(np.ascontiguousarray(m))


def toplu_iou(kesisim, birlesim):
    """Yarismanin istedigi bicim: toplam kesisim / toplam birlesim."""
    if birlesim <= 0:
        return 1.0
    return float(kesisim) / float(birlesim)
