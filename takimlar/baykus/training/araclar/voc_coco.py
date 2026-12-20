"""Pascal VOC (img/ + xml/) etiketlerini YOLOX'un okuduğu COCO biçimine çevirir. Tek sınıf: drone.

DUT Anti-UAV tespit seti bu biçimde (sınıf adı "UAV").
Kullanım: .venv/bin/python -I araclar/voc_coco.py veri/dut/det_test/test test
  -> veri/dut/det_test/test/annotations/test.json (görüntüler 'img' klasöründe)
Kaynak: https://github.com/wangdongdut/DUT-Anti-UAV (Apache-2.0)
"""

from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def cevir(kok: Path, ad: str, siniflar=("UAV", "drone")) -> dict:
    images, annotations = [], []
    for xml_yol in sorted((kok / "xml").glob("*.xml")):
        kok_el = ET.parse(xml_yol).getroot()
        dosya = kok_el.findtext("filename") or (xml_yol.stem + ".jpg")
        if not (kok / "img" / dosya).exists():
            continue
        w = int(float(kok_el.findtext("size/width")))
        h = int(float(kok_el.findtext("size/height")))
        iid = len(images) + 1
        images.append({"id": iid, "file_name": dosya, "width": w, "height": h})
        for ob in kok_el.findall("object"):
            if ob.findtext("name") not in siniflar:
                continue
            b = ob.find("bndbox")
            x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            annotations.append({"id": len(annotations) + 1, "image_id": iid, "category_id": 1,
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
    coco = {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "drone"}],
            "info": {"kaynak": "DUT Anti-UAV (Apache-2.0) https://github.com/wangdongdut/DUT-Anti-UAV"}}
    (kok / "annotations").mkdir(exist_ok=True)
    (kok / "annotations" / f"{ad}.json").write_text(json.dumps(coco))
    return coco


if __name__ == "__main__":
    c = cevir(Path(sys.argv[1]), sys.argv[2])
    print(f"{len(c['images'])} görüntü, {len(c['annotations'])} kutu")
