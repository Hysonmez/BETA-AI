#!/usr/bin/env python3
"""Builds test-seti/ from five MVTec AD categories (CC BY-NC-SA 4.0), via the HuggingFace
mirror foersben/mvtec-ad (mvtec-datasets.com is blocked on our network).

Per product: 20 references = first 20 of train/good (by name); 35 good queries = test/good,
topped up from train/good[20:] if needed; 35 defective queries = round-robin over the sorted
defect types of test/. Images resized to 640x640, JPEG quality 95.

    python3 build_testset.py --raw ~/mvtec_dl/raw --out ~/turkuaz_testset/test-seti
"""

import argparse
import csv
import json
import subprocess
import urllib.request
from pathlib import Path

import cv2

REPO = "foersben/mvtec-ad"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
PRODUCTS = {"vida": "screw", "somun": "metal_nut", "ilac": "pill", "transistor": "transistor", "sise": "bottle"}
N_REF, N_GOOD, N_BAD, SIZE = 20, 35, 35, 640


def listdir(path):
    with urllib.request.urlopen(f"{API}/{path}", timeout=30) as r:
        return json.load(r)


def files(path):
    return sorted(x["path"] for x in listdir(path) if x["type"] == "file" and x["path"].endswith(".png"))


def fetch(rel, raw: Path):
    dst = raw / rel
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["wget", "-q", "-c", "-t", "0", "-T", "30", "-O", str(dst), f"{RESOLVE}/{rel}"], check=True)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.raw.mkdir(parents=True, exist_ok=True)
    (a.out / "ornekler").mkdir(parents=True, exist_ok=True)
    for meta in ("license.txt", "readme.txt"):
        fetch(meta, a.raw)

    labels, sources = [], []
    for urun, cat in PRODUCTS.items():
        train = files(f"{cat}/train/good")
        test_good = files(f"{cat}/test/good")
        types = sorted(x["path"].split("/")[-1] for x in listdir(f"{cat}/test")
                       if x["type"] == "directory" and not x["path"].endswith("/good"))
        by_type = {t: files(f"{cat}/test/{t}") for t in types}
        refs = train[:N_REF]
        goods = (test_good + train[N_REF:])[:N_GOOD]
        bads, i = [], 0
        while len(bads) < N_BAD:
            for t in types:
                if i < len(by_type[t]) and len(bads) < N_BAD:
                    bads.append((by_type[t][i], t))
            i += 1
        plan = ([(p, "referans", 0, f"referans_{k + 1:03d}", "") for k, p in enumerate(refs)]
                + [(p, "sorgu", 0, f"sorgu_saglam_{k + 1:03d}", "") for k, p in enumerate(goods)]
                + [(p, "sorgu", 1, f"sorgu_kusurlu_{k + 1:03d}", t) for k, (p, t) in enumerate(bads)])
        assert len({p for p, *_ in plan}) == len(plan), f"{cat}: an image was picked twice"
        (a.out / "ornekler" / urun).mkdir(exist_ok=True)
        for rel, bolum, etiket, stem, kusur in plan:
            img = cv2.imread(str(fetch(rel, a.raw)), cv2.IMREAD_COLOR)
            if img is None:
                raise SystemExit(f"cannot read {rel}")
            img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            name = f"{urun}/{stem}.jpg"
            cv2.imwrite(str(a.out / "ornekler" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            labels.append([name, urun, bolum, etiket])
            sources.append([name, cat, rel, kusur or ("good" if etiket == 0 else "")])
        print(f"{urun:10s} ({cat}): ref {len(refs)}, good {len(goods)} "
              f"(test/good {min(len(test_good), N_GOOD)}), defect {len(bads)} over {len(types)} types", flush=True)

    with open(a.out / "etiketler.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya_adi", "urun", "bolum", "etiket"])
        w.writerows(labels)
    with open(a.out / "kaynak.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dosya_adi", "mvtec_kategori", "mvtec_dosyasi", "kusur_turu"])
        w.writerows(sources)
    print("images:", len(labels))


if __name__ == "__main__":
    main()
