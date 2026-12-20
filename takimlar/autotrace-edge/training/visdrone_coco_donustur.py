#!/usr/bin/env python3
"""VisDrone2019-DET train ve val bölümlerini edgeai-modelmaker nesne tespiti biçimine çevirir.

Biçim (edgeai-modelmaker README, "Object Detection dataset format"):
  <cikti>/<bolme>/images/*.jpg
  <cikti>/<bolme>/annotations/instances.json   COCO; tek kategori {"id": 1, "name": "person"}
İnsan = pedestrian + people. Yok sayılan bölgeler görüntüde griyle örtülür (test setiyle aynı işlem).
Görüntü en uzun kenarı 1280 olacak şekilde küçültülür ve çıkarımdaki gibi 3x2 örtüşmeli parçalara
bölünür; böylece eğitimdeki insan boyutları kartta görülenle aynı olur. Merkezi parçada kalan kutular alınır.
Test-dev bölümü burada KULLANILMAZ; test seti yalnızca oradan üretilir.

Kullanım:
  python3 training/visdrone_coco_donustur.py --visdrone ~/veri --cikti ~/veri/visdrone_person
  (~/veri altında VisDrone2019-DET-train ve VisDrone2019-DET-val klasörleri olmalı)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visdrone_ortak import bolgeleri_ort, bolme_klasorleri, ek_aciklama_oku  # noqa: E402

BOLMELER = {"train": "VisDrone2019-DET-train", "val": "VisDrone2019-DET-val"}


def parcalar(w: int, h: int, sx: int, sy: int, ortusme: float):
    """src/tespit.py ile aynı parça yerleşimi: (x0, y0, x1, y1) listesi."""
    pw, ph = int(np.ceil(w / sx * (1 + ortusme))), int(np.ceil(h / sy * (1 + ortusme)))
    xs = np.linspace(0, max(0, w - pw), sx).astype(int)
    ys = np.linspace(0, max(0, h - ph), sy).astype(int)
    return [(int(x0), int(y0), int(min(w, x0 + pw)), int(min(h, y0 + ph))) for y0 in ys for x0 in xs]


def donustur(kaynak: Path, hedef: Path, en_kucuk_kenar: int, insansizlari_al: bool,
             azami_kenar: int, parca: tuple[int, int], ortusme: float) -> tuple[int, int]:
    goruntu_dizini, aciklama_dizini = bolme_klasorleri(kaynak)
    (hedef / "images").mkdir(parents=True, exist_ok=True)
    (hedef / "annotations").mkdir(parents=True, exist_ok=True)
    coco = {"info": {"description": "VisDrone2019-DET person subset (pedestrian+people), tiled"},
            "categories": [{"id": 1, "name": "person", "supercategory": "person"}],
            "images": [], "annotations": []}
    ann_id, img_id = 1, 0
    for g in sorted(goruntu_dizini.glob("*.jpg")):
        insanlar, yok_say = ek_aciklama_oku(aciklama_dizini / (g.stem + ".txt"))
        img = bolgeleri_ort(cv2.imread(str(g)), yok_say)
        h, w = img.shape[:2]
        oran = min(1.0, azami_kenar / max(h, w))  # test setiyle aynı ölçek
        if oran < 1.0:
            img = cv2.resize(img, (round(w * oran), round(h * oran)), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]
        kutular = np.asarray(insanlar, dtype=np.float32).reshape(-1, 4) * oran
        for pi, (x0, y0, x1, y1) in enumerate(parcalar(w, h, *parca, ortusme)):
            secili = []
            for x, y, bw, bh in kutular:
                cx, cy = x + bw / 2, y + bh / 2
                if not (x0 <= cx < x1 and y0 <= cy < y1):
                    continue
                ax1, ay1 = max(x, x0) - x0, max(y, y0) - y0
                ax2, ay2 = min(x + bw, x1) - x0, min(y + bh, y1) - y0
                if min(ax2 - ax1, ay2 - ay1) >= en_kucuk_kenar:
                    secili.append([float(ax1), float(ay1), float(ax2 - ax1), float(ay2 - ay1)])
            if not secili and not insansizlari_al:
                continue
            img_id += 1
            ad = f"{g.stem}_p{pi}.jpg"
            cv2.imwrite(str(hedef / "images" / ad), img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            coco["images"].append({"id": img_id, "file_name": ad, "width": x1 - x0, "height": y1 - y0})
            for bx in secili:
                coco["annotations"].append({"id": ann_id, "image_id": img_id, "category_id": 1,
                                            "bbox": bx, "area": bx[2] * bx[3], "iscrowd": 0})
                ann_id += 1
    (hedef / "annotations" / "instances.json").write_text(json.dumps(coco))
    return len(coco["images"]), len(coco["annotations"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--visdrone", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--en-kucuk-kenar", type=int, default=2, help="bu pikselden küçük kutuları at")
    ap.add_argument("--insansizlari-al", action="store_true", help="insan içermeyen parçaları da ekle")
    ap.add_argument("--azami-kenar", type=int, default=1280, help="test setiyle aynı küçültme")
    ap.add_argument("--parca", default="3x2", help="çıkarımla aynı parçalama; 1x1 = parçalama yok")
    ap.add_argument("--ortusme", type=float, default=0.15)
    a = ap.parse_args()
    for bolme, klasor in BOLMELER.items():
        n_img, n_ann = donustur(a.visdrone / klasor, a.cikti / bolme, a.en_kucuk_kenar, a.insansizlari_al,
                                  a.azami_kenar, tuple(int(v) for v in a.parca.split("x")), a.ortusme)
        print(f"{bolme}: {n_img} görüntü, {n_ann} insan kutusu -> {a.cikti / bolme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
