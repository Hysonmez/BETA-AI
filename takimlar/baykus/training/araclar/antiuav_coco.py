"""Anti-UAV300 RGB (visible) videoları -> YOLOX için COCO tespit seti.

Her dizide visible.mp4 ve visible.json var. Json: "exist" (kare başına 0/1) ve "gt_rect" (kare başına
[x, y, w, h], hedef yoksa boş liste). Tek hedef, tek sınıf "drone". Hedefin görünmediği kareler kutusuz
(negatif) örnek olarak alınır.

Bölümler veri setinin kendi bölümleri: train (160 dizi), val (67), test (91). test, DUT testi gibi
dokunulmamış son test seti olarak ayrılır.

Kullanım: .venv/bin/python -I araclar/antiuav_coco.py veri/antiuav300/ham veri/antiuav300_coco --adim 10
Kaynak: https://github.com/ZhaoJ9014/Anti-UAV (MIT)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kok", type=Path)
    ap.add_argument("cikti", type=Path)
    ap.add_argument("--adim", type=int, default=10, help="her kaç karede bir (eğitim)")
    ap.add_argument("--adim-deg", type=int, default=20, help="her kaç karede bir (val/test)")
    a = ap.parse_args()
    for b in ("train", "val", "test"):
        adim = a.adim if b == "train" else a.adim_deg
        c = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "drone"}],
             "info": {"kaynak": "Anti-UAV300 RGB (MIT), https://github.com/ZhaoJ9014/Anti-UAV"}}
        uyumsuz = 0
        for d in sorted(p for p in (a.kok / b).iterdir() if (p / "visible.json").exists()):
            e = json.loads((d / "visible.json").read_text())
            exist, rect = e["exist"], e["gt_rect"]
            cap = cv2.VideoCapture(str(d / "visible.mp4"))
            n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if abs(n_video - len(exist)) > 1:
                uyumsuz += 1
            hedef = a.cikti / b / "images" / d.name
            hedef.mkdir(parents=True, exist_ok=True)
            i = 0
            while i < len(exist):
                ok, img = cap.read()
                if not ok:
                    break
                if i % adim == 0:
                    ad = f"{d.name}/{i:04d}.jpg"
                    cv2.imwrite(str(a.cikti / b / "images" / ad), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    iid = len(c["images"]) + 1
                    c["images"].append({"id": iid, "file_name": ad, "width": img.shape[1], "height": img.shape[0]})
                    r = rect[i] if i < len(rect) else []
                    if exist[i] and len(r) == 4 and r[2] >= 1 and r[3] >= 1:
                        x, y, w, h = map(float, r)
                        c["annotations"].append({"id": len(c["annotations"]) + 1, "image_id": iid, "category_id": 1,
                                                 "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
                i += 1
            cap.release()
        (a.cikti / b / "annotations").mkdir(parents=True, exist_ok=True)
        (a.cikti / b / "annotations" / f"{b}.json").write_text(json.dumps(c))
        bos = len(c["images"]) - len({x["image_id"] for x in c["annotations"]})
        print(f"{b}: {len(c['images'])} görüntü ({bos} drone'suz), {len(c['annotations'])} kutu, "
              f"kare sayısı etiketle uyuşmayan video: {uyumsuz}", flush=True)


if __name__ == "__main__":
    main()
