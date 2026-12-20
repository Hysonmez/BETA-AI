"""Halmstad Drone Detection Dataset (görünür ışık videoları) -> YOLOX için COCO tespit seti.

Etiketler MATLAB Video Labeler 'groundTruth' nesnesi (.mat, MCOS). Kendi okuyucumuz araclar/mat5.py ile
açılır: MCOS özellik listesinde 'LabelData' alanlı yapı bulunur; her kare için DRONE, BIRD, AIRPLANE,
HELICOPTER alanlarında N×4 [x y w h] dikdörtgenler (MATLAB, 1 tabanlı piksel) vardır.

Tek sınıf "drone" üretilir; kuş, uçak ve helikopter videolarındaki kareler kutusuz (negatif) örnek olur.

Kullanım: .venv/bin/python -I araclar/halmstad_coco.py veri/halmstad veri/halmstad_coco --adim 10
Kaynak: https://github.com/DroneDetectionThesis/Drone-detection-dataset (CC0-1.0 / Zenodo "Other (Open)")
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mat5  # noqa: E402


def etiketleri_oku(yol: Path) -> list[dict]:
    """Kare başına {sınıf: [[x, y, w, h], ...]} (0 tabanlı piksel)."""
    d = mat5.oku(yol)
    fw = next(v for v in d.values() if v.sinif == 9)  # __function_workspace__ (uint8)
    ozellikler = mat5.calisma_alani(fw.veri).veri[0]["MCOS"].veri.veri
    gt = next(x for x in ozellikler if isinstance(x, mat5.Dizi) and x.sinif == mat5.MX_STRUCT
              and "LabelData" in x.alanlar)
    kayitlar = gt.veri[0]["LabelData"].veri
    sonuc = []
    for k in kayitlar:
        kare = {}
        for sinif in ("DRONE", "BIRD", "AIRPLANE", "HELICOPTER"):
            v = k.get(sinif)
            if isinstance(v, mat5.Dizi) and isinstance(v.veri, np.ndarray) and v.veri.size >= 4:
                kutular = np.asarray(v.veri, float).reshape(-1, 4)
                kutular[:, :2] -= 1.0  # MATLAB 1 tabanlı
                kare[sinif] = kutular.tolist()
        sonuc.append(kare)
    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kok", type=Path)
    ap.add_argument("cikti", type=Path)
    ap.add_argument("--adim", type=int, default=10, help="her kaç karede bir")
    ap.add_argument("--val-orani", type=float, default=0.2, help="video bazında doğrulama payı")
    ap.add_argument("--tohum", type=int, default=0)
    a = ap.parse_args()
    klasor = next(a.kok.glob("*/Data/Video_V"))
    videolar = sorted(klasor.glob("V_*_LABELS.mat"))
    rng = random.Random(a.tohum)
    # Bölme video bazında: aynı videonun kareleri hem eğitimde hem doğrulamada olmasın
    turler: dict[str, list] = {}
    for m in videolar:
        turler.setdefault(m.stem.split("_")[1], []).append(m)
    bolum_of = {}
    for tur, liste in turler.items():
        rng.shuffle(liste)
        n_val = max(1, round(len(liste) * a.val_orani))
        for i, m in enumerate(liste):
            bolum_of[m] = "val" if i < n_val else "train"
    coco = {b: {"images": [], "annotations": [], "categories": [{"id": 1, "name": "drone"}],
                "info": {"kaynak": "Halmstad Drone Detection Dataset (CC0-1.0)"}} for b in ("train", "val")}
    hata = 0
    for m in videolar:
        b = bolum_of[m]
        video = m.with_name(m.name.replace("_LABELS.mat", ".mp4"))
        try:
            etiket = etiketleri_oku(m)
        except Exception as e:
            print(f"{m.name}: etiket okunamadı: {e}")
            hata += 1
            continue
        cap = cv2.VideoCapture(str(video))
        hedef = a.cikti / b / "images" / video.stem
        hedef.mkdir(parents=True, exist_ok=True)
        i = 0
        while True:
            ok, img = cap.read()
            if not ok or i >= len(etiket):
                break
            if i % a.adim == 0:
                ad = f"{video.stem}/{i:04d}.jpg"
                cv2.imwrite(str(a.cikti / b / "images" / ad), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                c = coco[b]
                iid = len(c["images"]) + 1
                c["images"].append({"id": iid, "file_name": ad, "width": img.shape[1], "height": img.shape[0],
                                    "tur": video.stem.split("_")[1]})
                for x, y, w, h in etiket[i].get("DRONE", []):
                    if w >= 1 and h >= 1:
                        c["annotations"].append({"id": len(c["annotations"]) + 1, "image_id": iid, "category_id": 1,
                                                 "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
            i += 1
        cap.release()
    for b, c in coco.items():
        (a.cikti / b / "annotations").mkdir(parents=True, exist_ok=True)
        (a.cikti / b / "annotations" / f"{b}.json").write_text(json.dumps(c))
        bos = len(c["images"]) - len({x["image_id"] for x in c["annotations"]})
        print(f"{b}: {len(c['images'])} görüntü ({bos} drone'suz), {len(c['annotations'])} drone kutusu")
    print(f"okunamayan etiket dosyası: {hata}")


if __name__ == "__main__":
    main()
