"""İnce ayar eğitim kümesini üretir (COCO biçimi). İki adım:

1) Zor negatifler: insansız görüntülerin 640x640 karolarından temel modelin güven >= 0,35 ile
   insan sandıkları, "insan yok" örneği olarak eklenir (--insansiz).
2) Etiketli ek görüntüler (--ek, YOLO biçimi; boş etiket = insansız): kare 0,75 ve 0,5 ölçeğe
   küçültülür; insanların çevresinden ve temel modelin yanlış alarm verdiği yerlerden karo kesilir.
   Temiz karoların sentetik sisli ve Fast DCP ile iyileştirilmiş sürümleri de yazılır.

Kullanım:
  python ince_ayar_veri.py --veri veri_coco --model temel.onnx --insansiz <klasor> [<klasor> ...]
                           --ek <klasor/train> --out veri_ince_ayar
"""
import argparse
import glob
import json
import os
import shutil
import sys

import cv2
import numpy as np

KOK = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(KOK, "..", "src"), KOK]

from analiz import analiz_et                  # noqa: E402
from imgproc.degrade import add_haze          # noqa: E402
from imgproc.enhance import fast_dcp          # noqa: E402
from pipeline import Hat, goruntu_oku         # noqa: E402
from tespit import KARO, Tespitci, karo_baslangiclari   # noqa: E402

UZANTILAR = (".jpg", ".jpeg", ".png")
rng = np.random.default_rng(7)


class Kume:
    """COCO eğitim kümesine karo ekler."""

    def __init__(self, kok):
        self.kok = kok
        self.yol = os.path.join(kok, "annotations", "instances_train2017.json")
        with open(self.yol, encoding="utf-8") as f:
            self.j = json.load(f)
        self.gid = max(i["id"] for i in self.j["images"])
        self.kid = max(a["id"] for a in self.j["annotations"])

    def ekle(self, ad, karo, kutular=()):
        self.gid += 1
        cv2.imwrite(os.path.join(self.kok, "train2017", ad), karo, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.j["images"].append({"id": self.gid, "file_name": ad,
                                 "width": karo.shape[1], "height": karo.shape[0]})
        for x1, y1, x2, y2 in kutular:
            self.kid += 1
            w, h = float(x2 - x1), float(y2 - y1)
            self.j["annotations"].append({
                "id": self.kid, "image_id": self.gid, "category_id": 1, "iscrowd": 0,
                "bbox": [round(float(x1), 1), round(float(y1), 1), round(w, 1), round(h, 1)],
                "area": round(w * h, 1)})

    def kaydet(self):
        with open(self.yol, "w", encoding="utf-8") as f:
            json.dump(self.j, f)


def zor_negatifler(kume, model, klasorler):
    tespitci, n = Tespitci(model, None), 0
    yollar = sorted(p for k in klasorler for p in glob.glob(os.path.join(k, "**", "*.*"), recursive=True)
                    if p.lower().endswith(UZANTILAR))
    for yol in yollar:
        kare = goruntu_oku(yol)
        for y in karo_baslangiclari(kare.shape[0]):
            for x in karo_baslangiclari(kare.shape[1]):
                karo = kare[y:y + KARO, x:x + KARO]
                if len(tespitci.karo_tespit(karo, 0.35)[1]):
                    kume.ekle("zor_%04d.jpg" % n, karo)
                    n += 1
    return n


def pencere(cx, cy, w, h, oynama=180):
    """Merkezi (cx, cy) çevresinde rastgele kaydırılmış 640x640 pencerenin sol üst köşesi."""
    return (int(np.clip(cx - 320 + rng.integers(-oynama, oynama + 1), 0, w - KARO)),
            int(np.clip(cy - 320 + rng.integers(-oynama, oynama + 1), 0, h - KARO)))


def kesisir(p, b):
    return b[0] < p[0] + KARO and b[2] > p[0] and b[1] < p[1] + KARO and b[3] > p[1]


def insan_pencereleri(kutular, w, h):
    """Yakın duran insanları gruplar; her grubu tümüyle içeren bir pencere seçer."""
    pencereler, kalan = [], list(kutular)
    while kalan:
        grup = [kalan.pop(0)]
        for k in list(kalan):
            t = grup + [k]
            if (max(q[2] for q in t) - min(q[0] for q in t) < 460
                    and max(q[3] for q in t) - min(q[1] for q in t) < 460):
                grup = t
                kalan.remove(k)
        x1, y1 = min(q[0] for q in grup), min(q[1] for q in grup)
        x2, y2 = max(q[2] for q in grup), max(q[3] for q in grup)
        for _ in range(200):
            p = pencere((x1 + x2) / 2, (y1 + y2) / 2, w, h)
            if p[0] <= x1 and p[1] <= y1 and p[0] + KARO >= x2 and p[1] + KARO >= y2:
                break
        else:
            p = pencere((x1 + x2) / 2, (y1 + y2) / 2, w, h, 0)
        pencereler.append(p)
    return pencereler


def yanlis_pencereleri(hat, kare, gercek, w, h):
    """Temel modelin insan olmayan yerde güven >= 0,25 verdiği noktalardan pencereler."""
    kutular, skorlar, _ = hat.isle(kare)
    secilen = []
    for k in kutular[np.argsort(-skorlar)]:
        if any(kesisir((k[0] - 1, k[1] - 1), g) and min(k[2], g[2]) > max(k[0], g[0])
               and min(k[3], g[3]) > max(k[1], g[1]) for g in gercek):
            continue
        cx, cy = (k[0] + k[2]) / 2, (k[1] + k[3]) / 2
        if any(x <= cx < x + KARO and y <= cy < y + KARO for x, y in secilen):
            continue
        for _ in range(30):
            p = pencere(cx, cy, w, h)
            if not any(kesisir(p, g) for g in gercek):
                secilen.append(p)
                break
        if len(secilen) == (1 if gercek else 3):
            break
    return secilen


def sisle(karo):
    return add_haze(karo, rng, t=float(rng.uniform(0.3, 0.8)))[0]


def ek_goruntuler(kume, model, klasor):
    hat, n, karo_sayisi = Hat(model, None, "yok", 0.25, (1.0,)), 0, 0
    for yol in sorted(glob.glob(os.path.join(klasor, "images", "*.*"))):
        ad = os.path.splitext(os.path.basename(yol))[0]
        kare = goruntu_oku(yol)
        h0, w0 = kare.shape[:2]
        gercek0 = []
        with open(os.path.join(klasor, "labels", ad + ".txt"), encoding="utf-8") as f:
            for satir in f:
                if satir.strip():
                    _, cx, cy, w, h = map(float, satir.split())
                    gercek0.append([(cx - w / 2) * w0, (cy - h / 2) * h0, (cx + w / 2) * w0, (cy + h / 2) * h0])
        sisli = analiz_et(kare)["sisli"]
        kisa = ad.split("_jpg")[0]                      # Roboflow ekini at
        for olcek in (0.75, 0.5):
            kucuk = cv2.resize(kare, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
            H, W = kucuk.shape[:2]
            gercek = [[q * olcek for q in g] for g in gercek0]
            pencereler = insan_pencereleri(gercek, W, H) + yanlis_pencereleri(hat, kucuk, gercek, W, H)
            if not pencereler:
                pencereler = [(int(rng.integers(0, W - KARO + 1)), int(rng.integers(0, H - KARO + 1)))]
            for x, y in pencereler:
                n += 1
                kirp = kucuk[y:y + KARO, x:x + KARO]
                ic = []
                for q in gercek:
                    c = [max(q[0] - x, 0), max(q[1] - y, 0), min(q[2] - x, KARO), min(q[3] - y, KARO)]
                    if (c[2] > c[0] and c[3] > c[1]
                            and (c[2] - c[0]) * (c[3] - c[1]) >= 0.5 * (q[2] - q[0]) * (q[3] - q[1])):
                        ic.append(c)
                if sisli:      # zaten sisli görüntüye sis eklenmez
                    surumler = [("ham", kirp), ("iyi", fast_dcp(kirp))]
                else:
                    surumler = [("temiz", kirp), ("sis-ham", sisle(kirp)), ("sis-iyi", fast_dcp(sisle(kirp)))]
                for kosul, goruntu in surumler:
                    kume.ekle("ek_%s_%04d_%s.jpg" % (kisa, n, kosul), goruntu, ic)
                    karo_sayisi += 1
    return karo_sayisi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--veri", required=True, help="temel eğitim kümesi (coco_donustur.py çıktısı)")
    ap.add_argument("--model", required=True, help="temel modelin ONNX dosyası")
    ap.add_argument("--insansiz", nargs="+", default=[], help="insansız görüntü klasörleri")
    ap.add_argument("--ek", required=True, help="images/ ve labels/ içeren klasör")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    shutil.copytree(a.veri, a.out)        # klasör varsa hata verir
    kume = Kume(a.out)
    print("zor negatif karo:", zor_negatifler(kume, a.model, a.insansiz))
    print("ek karo:", ek_goruntuler(kume, a.model, a.ek))
    kume.kaydet()
    print("toplam eğitim karosu:", len(kume.j["images"]))


if __name__ == "__main__":
    main()
