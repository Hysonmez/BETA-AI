#!/usr/bin/env python3
"""COCO JSON dosyasını görüntü bazında eğitim ve doğrulama olarak ikiye böler.

Aynı görüntünün tüm kutuları aynı tarafa düşer. Bölme sabit bir tohumla
(seed) yapıldığı için her çalıştırmada aynı sonuç çıkar.

Kullanım:
    python3 split_coco.py --giris instances_train.json \
        --egitim-cikti dfire_full/annotations/instances_train.json \
        --dogrulama-cikti dfire_full/annotations/instances_val.json \
        --oran 0.1 --tohum 0
"""
import argparse
import json
import os
import random
from collections import Counter


def alt_kume(veri, kimlikler):
    return {
        "info": veri.get("info", {}),
        "licenses": veri.get("licenses", []),
        "images": [g for g in veri["images"] if g["id"] in kimlikler],
        "annotations": [a for a in veri["annotations"] if a["image_id"] in kimlikler],
        "categories": veri["categories"],
    }


def ozet(ad, kume):
    adlar = {k["id"]: k["name"] for k in kume["categories"]}
    kutular = Counter(adlar[a["category_id"]] for a in kume["annotations"])
    kutulu = {a["image_id"] for a in kume["annotations"]}
    bos = sum(1 for g in kume["images"] if g["id"] not in kutulu)
    kutu_metni = ", ".join(f"{k}: {v}" for k, v in sorted(kutular.items()))
    print(f"{ad:11s}: {len(kume['images']):6d} görüntü ({bos} boş) | kutular -> {kutu_metni}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--giris", required=True)
    ap.add_argument("--egitim-cikti", required=True)
    ap.add_argument("--dogrulama-cikti", required=True)
    ap.add_argument("--oran", type=float, default=0.1, help="doğrulamaya ayrılacak görüntü oranı")
    ap.add_argument("--tohum", type=int, default=0)
    args = ap.parse_args()

    with open(args.giris, encoding="utf-8") as f:
        veri = json.load(f)

    kimlikler = [g["id"] for g in veri["images"]]
    random.Random(args.tohum).shuffle(kimlikler)
    n_dogrulama = round(len(kimlikler) * args.oran)
    dogrulama = set(kimlikler[:n_dogrulama])
    egitim = set(kimlikler[n_dogrulama:])

    for yol, kume_kimlikleri in ((args.egitim_cikti, egitim), (args.dogrulama_cikti, dogrulama)):
        os.makedirs(os.path.dirname(os.path.abspath(yol)), exist_ok=True)
        with open(yol, "w", encoding="utf-8") as f:
            json.dump(alt_kume(veri, kume_kimlikleri), f)

    ozet("Tümü", veri)
    ozet("Eğitim", alt_kume(veri, egitim))
    ozet("Doğrulama", alt_kume(veri, dogrulama))


if __name__ == "__main__":
    main()
