"""YOLO biçimli veri setini (images/, labels/) YOLOX'un okuduğu COCO biçimine çevirir.

    python coco_donustur.py --veri <veri_seti> --out veri_coco
"""
import argparse
import glob
import json
import os
import shutil

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True)
    ap.add_argument("--out", default="veri_coco")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "annotations"))
    for bolme in ("train", "val"):
        hedef = os.path.join(a.out, bolme + "2017")
        os.makedirs(hedef)
        goruntuler, kutular = [], []
        for no, yol in enumerate(sorted(glob.glob(os.path.join(a.veri, "images", bolme, "*.jpg"))), 1):
            ad = os.path.basename(yol)
            shutil.copy2(yol, os.path.join(hedef, ad))
            w, h = Image.open(yol).size
            goruntuler.append({"id": no, "file_name": ad, "width": w, "height": h})
            with open(os.path.join(a.veri, "labels", bolme, ad[:-4] + ".txt"), encoding="utf-8") as f:
                for satir in f:
                    if satir.strip():
                        _, x, y, gw, gh = map(float, satir.split())
                        kutular.append({"id": len(kutular) + 1, "image_id": no, "category_id": 1, "iscrowd": 0,
                                        "bbox": [(x - gw / 2) * w, (y - gh / 2) * h, gw * w, gh * h],
                                        "area": gw * w * gh * h})
        with open(os.path.join(a.out, "annotations", "instances_%s2017.json" % bolme), "w") as f:
            json.dump({"images": goruntuler, "annotations": kutular,
                       "categories": [{"id": 1, "name": "human"}]}, f)
        print(bolme, len(goruntuler), "görüntü", len(kutular), "kutu")


if __name__ == "__main__":
    main()
