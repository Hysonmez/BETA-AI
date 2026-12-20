"""Engelsiz Rota veri setini FiftyOne’a kalıcı olarak yükler.

Kullanım: .venv_fo/bin/python -I training/veri_hazirlama/fiftyone_yukle.py <veri_seti_klasoru> <onbellek_klasoru>
Derinlik, görüntülemek için 8 bitlik ısı haritasına çevrilip önbellek klasörüne yazılır
(0-255 = 0-20 m; 20 m'den uzak 255; 0 = geçersiz). Asıl veri setine dokunulmaz.
"""
import csv
import json
import os
import sys

import cv2
import fiftyone as fo
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from siniflar import RENKLER, SINIFLAR  # noqa: E402

KOK, ONB = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
ADI = "zemin_gozu"

meta = {r["ad"]: r for r in csv.DictReader(open(f"{KOK}/meta/metadata.csv"))}
ayrinti = {}
for f in os.listdir(f"{KOK}/meta"):
    if f.startswith("kayitlar_"):
        for line in open(f"{KOK}/meta/{f}"):
            k = json.loads(line)
            ayrinti[k["ad"]] = k

# FiftyOne 0 değerini boş sayıp çizmez. Görüntüleme kopyasında: 0 = belirsiz (boyasız),
# sınıf i -> i + 1. Asıl maskeler değişmez.
hedefler = {i + 1: s for i, s in enumerate(SINIFLAR)}
GORSEL_LUT = np.zeros(256, np.uint8)
GORSEL_LUT[:len(SINIFLAR)] = np.arange(1, len(SINIFLAR) + 1)

ds = fo.Dataset(ADI, overwrite=True, persistent=True)
ds.default_mask_targets = hedefler
renkler = [{"intTarget": i + 1, "color": "#%02x%02x%02x" % c} for i, c in enumerate(RENKLER)]
ds.app_config.color_scheme = fo.ColorScheme(color_by="value", default_mask_targets_colors=renkler,
                                            opacity=0.55)

ornekler = []
for b in ("train", "val"):
    for line in open(f"{KOK}/lists/{b}.txt"):
        img, msk, dep = line.split()
        ad = os.path.basename(img)[:-4]
        m, k = meta[ad], ayrinti[ad]
        px = [int(m[c]) for c in m if c.startswith("px_")]
        toplam = max(sum(px), 1)
        s = fo.Sample(filepath=f"{KOK}/{img}", tags=[b, m["kaynak"]])
        s["bolum"] = b
        s["kaynak"] = m["kaynak"]
        s["keskinlik"] = float(m["keskinlik"])
        gorsel = f"{ONB}/maske_gorsel/{b}/{ad}.png"
        if not os.path.exists(gorsel):
            os.makedirs(os.path.dirname(gorsel), exist_ok=True)
            cv2.imwrite(gorsel, GORSEL_LUT[cv2.imread(f"{KOK}/{msk}", cv2.IMREAD_UNCHANGED)])
        s["etiket"] = fo.Segmentation(mask_path=gorsel)
        s["maske_dosyasi"] = f"{KOK}/{msk}"
        for i, adi in enumerate(SINIFLAR):
            s[f"pay_{i}_{adi}"] = round(px[i] / toplam * 100, 3)
        s["pay_255_belirsiz"] = round(px[-1] / toplam * 100, 3)
        for alan in ("oturum", "kamera", "kare", "sekans", "yol_kesiti"):
            if alan in k:
                s[alan] = k[alan]
        if dep != "-":
            hedef = f"{ONB}/depth8/{b}/{ad}.png"
            if not os.path.exists(hedef):
                os.makedirs(os.path.dirname(hedef), exist_ok=True)
                d = cv2.imread(f"{KOK}/{dep}", cv2.IMREAD_UNCHANGED).astype(np.float32) / 256.0
                v = np.where(d > 0, np.clip(d / 20.0 * 254, 1, 255), 0).astype(np.uint8)
                cv2.imwrite(hedef, v)
            s["derinlik"] = fo.Heatmap(map_path=hedef, range=[0, 255])
        ornekler.append(s)
    print(b, "hazır", flush=True)

ds.add_samples(ornekler)
ds.compute_metadata(num_workers=8)
ds.save()
print("yüklendi:", len(ds), "örnek;", ds.count_values("kaynak"))
