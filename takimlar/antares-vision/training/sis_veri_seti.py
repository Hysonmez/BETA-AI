"""Karışık veri setinden (temiz + sis + karanlık) bu projenin sis odaklı setini üretir.

Karanlık karoların her biri, aynı orijinal görüntüde aynı konumdan kesilen sentetik sisli bir karoyla
değiştirilir (yarısı ham sisli, yarısı Fast DCP ile iyileştirilmiş). Etiketler aynen korunur ve sis
yoğunluğu (hafif / orta / yoğun) her bölmede dengelenir. Kaynak klasörlere yazılmaz.

    python sis_veri_seti.py --heridal <voc_klasoru> --sard <sard_klasoru> \
        --karisik <veri_hazirla_ciktisi> --out <yeni_klasor>
"""
import argparse
import collections
import csv
import glob
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from imgproc.degrade import add_haze  # noqa: E402
from imgproc.enhance import fast_dcp  # noqa: E402
from veri_hazirla import HERIDAL_SCALE, TILE, read_image, write_image  # noqa: E402

# iletim (t) aralıkları: t küçüldükçe sis yoğunlaşır
YOGUNLUK = {"yogun": (0.30, 0.467), "orta": (0.467, 0.633), "hafif": (0.633, 0.80)}
YENI_KOSUL = {"karanlik_iyi": "sis_ham", "karanlik_ham": "sis_iyi"}


def yogunluk(t):
    return "yogun" if t < 0.467 else "orta" if t < 0.633 else "hafif"


def main():
    ap = argparse.ArgumentParser()
    for arg in ("--heridal", "--sard", "--karisik", "--out"):
        ap.add_argument(arg, required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit("Cikti klasoru zaten var: " + a.out)
    sard = {os.path.basename(p): p for p in glob.glob(os.path.join(a.sard, "*", "images", "*"))}
    with open(os.path.join(a.karisik, "manifest.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def yol(kok, r, tur="images"):
        return os.path.join(kok, tur, r["bolme"], r["dosya"] + (".jpg" if tur == "images" else ".txt"))

    def karo(r):
        if r["kaynak"] == "her":
            img = read_image(os.path.join(a.heridal, "JPEGImages", r["orijinal"]))
            boyut = (int(4000 * HERIDAL_SCALE), int(3000 * HERIDAL_SCALE))
            img = cv2.resize(img, boyut, interpolation=cv2.INTER_AREA)
        else:
            img = read_image(sard[r["orijinal"]])
        x, y = int(r["x"]), int(r["y"])
        return img[y:y + TILE, x:x + TILE].copy()

    # yoğunluk planı: her bölme ve koşulda üç yoğunluk eşit sayıya tamamlanır
    plan = {}
    rng = np.random.default_rng(42)
    for bolme in ("train", "val"):
        for kosul in ("sis_ham", "sis_iyi"):
            eski = collections.Counter(yogunluk(float(r["t"])) for r in rows
                                       if r["bolme"] == bolme and r["kosul"] == kosul)
            yeni = [r for r in rows if r["bolme"] == bolme and YENI_KOSUL.get(r["kosul"]) == kosul]
            toplam = sum(eski.values()) + len(yeni)
            gerek = {b: toplam // 3 + (i < toplam % 3) - eski[b] for i, b in enumerate(YOGUNLUK)}
            etiketler = [b for b, n in gerek.items() for _ in range(n)]
            assert min(gerek.values()) >= 0 and len(etiketler) == len(yeni), (bolme, kosul, gerek)
            for r, i in zip(yeni, rng.permutation(len(etiketler))):
                plan[r["dosya"]] = (kosul, etiketler[i])

    for tur in ("images", "labels"):
        for bolme in ("train", "val"):
            os.makedirs(os.path.join(a.out, tur, bolme))
    for ad in ("data.yaml", "val_temiz_heridal.txt", "val_temiz_sard.txt"):
        shutil.copy2(os.path.join(a.karisik, ad), os.path.join(a.out, ad))

    def uret(oge):
        i, r = oge
        if r["dosya"] not in plan:
            for tur in ("images", "labels"):
                shutil.copy2(yol(a.karisik, r, tur), yol(a.out, r, tur))
            return dict(r)
        kosul, b = plan[r["dosya"]]
        g = np.random.default_rng([42, i])
        alt, ust = YOGUNLUK[b]
        t = max(min(round(float(g.uniform(alt, ust)), 3), round(ust - 0.001, 3)), alt)
        img, parametre = add_haze(karo(r), g, t=t)
        ad = r["dosya"].replace(r["kosul"].replace("_", "-"), kosul.replace("_", "-"))
        yeni = dict(r, kosul=kosul, dosya=ad, gamma="", photons="", sigma="", **parametre)
        write_image(yol(a.out, yeni), fast_dcp(img) if kosul == "sis_iyi" else img)
        shutil.copy2(yol(a.karisik, r, "labels"), yol(a.out, yeni, "labels"))
        return yeni

    with ThreadPoolExecutor(8) as ex:
        sonuc = list(ex.map(uret, enumerate(rows)))
    sonuc.sort(key=lambda r: (r["bolme"], r["dosya"]))
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(sonuc)
    for bolme in ("train", "val"):
        alt_kume = [r for r in sonuc if r["bolme"] == bolme]
        print(bolme, len(alt_kume), dict(collections.Counter(r["kosul"] for r in alt_kume)))


if __name__ == "__main__":
    main()
