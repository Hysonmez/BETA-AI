"""Bir klasördeki görüntülerden etiketsiz (drone'suz) COCO json'u yazar: kök/annotations/<ad>.json.

Kullanım: .venv/bin/python araclar/negatif_coco.py <kök> <resim_klasörü> <json_adı>
Ör.:      .venv/bin/python araclar/negatif_coco.py veri/aot/egitim goruntuler train.json
"""
import json
import sys
from pathlib import Path

from PIL import Image

kok, klasor, ad = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
resimler = []
for i, p in enumerate(sorted((kok / klasor).glob("*.jpg")), 1):
    with Image.open(p) as im:
        en, boy = im.size
    resimler.append({"id": i, "file_name": p.name, "width": en, "height": boy})
(kok / "annotations").mkdir(exist_ok=True)
json.dump({"images": resimler, "annotations": [],
           "categories": [{"id": 1, "name": "drone"}]},
          open(kok / "annotations" / ad, "w"))
print(f"{kok / 'annotations' / ad}: {len(resimler)} görüntü, 0 etiket")
