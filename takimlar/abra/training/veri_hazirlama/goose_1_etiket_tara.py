"""GOOSE adım 1: train ve val zip'lerinden (uzaktan, HTTP Range ile) labelids maskelerini okur.
Ham etiketi (GOOSE label_key) saklar, yeni şemaya göre histogram ve çakıl payını çıkarır.
Çıktı: <kok>/goose/ham_maskeler/<ad>.png (tam boy, GOOSE label_key)
       <kok>/goose/kareler.jsonl
       <kok>/goose/label_mapping.csv
"""
import concurrent.futures as cf
import io
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from siniflar import GOOSE_CAKIL_ADI, goose_lut, histogram  # noqa: E402
from uzak_zip import dosya_oku, uzak_zip  # noqa: E402

KOK = sys.argv[1]
URL = {s: f"https://goose-dataset.de/storage/goose_2d_{s}.zip" for s in ("train", "val")}
os.makedirs(f"{KOK}/goose/ham_maskeler", exist_ok=True)


def main():
    isler, csv_ilk = [], None
    for split, url in URL.items():
        z = uzak_zip(url)
        csv = dosya_oku(url, z.getinfo("goose_label_mapping.csv")).decode()
        if csv_ilk is None:
            csv_ilk = csv
            open(f"{KOK}/goose/label_mapping.csv", "w").write(csv)
        elif csv != csv_ilk:
            raise SystemExit("train ve val label_mapping farklı")
        lut, ids = goose_lut(csv.splitlines()[1:])
        cakil = ids[GOOSE_CAKIL_ADI]
        for zi in z.infolist():
            if zi.filename.endswith("_labelids.png"):
                base = zi.filename.split("/")[-1][: -len("_labelids.png")]
                img = zi.filename.replace("labels/", "images/").replace("_labelids.png", "_vis.png")
                isler.append((split, url, zi, base, img, lut, cakil))
    print("etiketli kare:", len(isler), flush=True)

    def isle(job):
        split, url, zi, base, img, lut, cakil = job
        out = f"{KOK}/goose/ham_maskeler/{base}.png"
        if os.path.exists(out):
            ham = np.array(Image.open(out))
        else:
            ham = np.array(Image.open(io.BytesIO(dosya_oku(url, zi))))
            if ham.ndim != 2 or ham.max() > 63:
                raise ValueError(f"beklenmeyen etiket: {zi.filename} {ham.shape} {ham.max()}")
            Image.fromarray(ham.astype(np.uint8)).save(out + ".tmp.png")
            os.replace(out + ".tmp.png", out)
        m = lut[ham]
        seq = zi.filename.split("/")[2]
        return {"ad": base, "bolum": split, "sekans": seq, "goruntu": img, "hist": histogram(m),
                "cakil_pay": round(float((ham == cakil).mean()), 5), "boyut": [m.shape[1], m.shape[0]]}

    n = 0
    with open(f"{KOK}/goose/kareler.jsonl", "w") as f, cf.ThreadPoolExecutor(24) as ex:
        for r in ex.map(isle, isler):
            f.write(json.dumps(r) + "\n")
            n += 1
            if n % 1000 == 0:
                print(n, flush=True)
    print("bitti", n)


main()
