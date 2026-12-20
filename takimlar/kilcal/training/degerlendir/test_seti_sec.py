"""VisA PCB1-4 test bölümünden dengeli, küçük test-seti/ üretir (segmentasyon biçimi).

Kurallar: toplam dosya <= 500 (görüntü + maske), toplam boyut <= 50 MB, yalnız split=test satırları
(eğitimle kesişim yok), kategori başına eşit normal/kusurlu, sabit tohum.
Varsayılan: 4 kategori x (30 normal + 30 kusurlu) = 240 görüntü + 240 maske = 480 dosya.
Görüntüler uzun kenar 512 px'e küçültülür, JPEG q=92 (model 256 girişli; küçültme ön işlemin parçası).

    python test_seti_sec.py --veri /veri/visa --cikti ../teslim/test-seti
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

PCB = ("pcb1", "pcb2", "pcb3", "pcb4")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--veri", type=Path, required=True)
    a.add_argument("--cikti", type=Path, required=True)
    a.add_argument("--normal", type=int, default=30, help="kategori başına normal")
    a.add_argument("--kusurlu", type=int, default=30, help="kategori başına kusurlu")
    a.add_argument("--uzun-kenar", type=int, default=512)
    a.add_argument("--kalite", type=int, default=92)
    a.add_argument("--tohum", type=int, default=2026)
    a.add_argument("--en-cok-dosya", type=int, default=500)
    a.add_argument("--en-cok-mb", type=float, default=50.0)
    o = a.parse_args()

    with open(o.veri / "split_csv" / "1cls.csv", newline="") as f:
        tum = [r for r in csv.DictReader(f) if r["object"] in PCB and r["split"] == "test"]
    rnd = random.Random(o.tohum)
    secim = []
    for k in PCB:
        nrm = sorted((r for r in tum if r["object"] == k and r["label"] == "normal"), key=lambda r: r["image"])
        anm = sorted((r for r in tum if r["object"] == k and r["label"] == "anomaly"), key=lambda r: r["image"])
        secim += rnd.sample(nrm, o.normal) + rnd.sample(anm, o.kusurlu)
    if 2 * len(secim) > o.en_cok_dosya:
        raise SystemExit(f"{2 * len(secim)} dosya > {o.en_cok_dosya}")

    g, m = o.cikti / "goruntuler", o.cikti / "maskeler"
    g.mkdir(parents=True, exist_ok=True); m.mkdir(parents=True, exist_ok=True)
    kayit = []
    rnd.shuffle(secim)  # dosya adı etiketi ele vermesin: <kategori>_<sıra>
    for sira, r in enumerate(secim):
        ad = f"{r['object']}_{sira:03d}"
        img = Image.open(o.veri / r["image"]).convert("RGB")
        olcek = o.uzun_kenar / max(img.size)
        boyut = (round(img.width * olcek), round(img.height * olcek))
        img.resize(boyut, Image.BILINEAR).save(g / f"{ad}.jpg", quality=o.kalite)
        if r["mask"]:
            mk = (np.asarray(Image.open(o.veri / r["mask"]).convert("L")) > 0).astype(np.uint8)
            mk = Image.fromarray(mk).resize(boyut, Image.NEAREST)
        else:
            mk = Image.new("L", boyut, 0)
        mk.save(m / f"{ad}.png", optimize=True)
        kayit.append({"ad": ad, "kaynak": r["image"], "kategori": r["object"], "etiket": r["label"]})

    mb = sum(p.stat().st_size for p in o.cikti.rglob("*") if p.is_file()) / 2 ** 20
    dosya = sum(1 for p in o.cikti.rglob("*") if p.is_file())
    (o.cikti / "kaynak.json").write_text(json.dumps({"tohum": o.tohum, "ornekler": kayit}, indent=1))
    print(f"{len(secim)} görüntü, {dosya} dosya, {mb:.1f} MB")
    if mb > o.en_cok_mb:
        raise SystemExit(f"boyut {mb:.1f} MB > {o.en_cok_mb}")


if __name__ == "__main__":
    main()
