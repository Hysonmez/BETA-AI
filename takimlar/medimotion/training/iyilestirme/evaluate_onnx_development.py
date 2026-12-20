"""Validate the exported model and production view merge on development images."""
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, '/tmp/medimotion-work/checkout/takimlar/medimotion/src')
from tam_kare import infer_full_frame

data = Path('/tmp/medimotion-data/improved-coco')
kind = sys.argv[1] if len(sys.argv) > 1 else 'candidate'
model = Path('/tmp/medimotion-baseline-reference' if kind == 'baseline' else '/tmp/medimotion-candidate') / 'medimotion_yolox_nano_lite.onnx'
original = json.loads((data / 'annotations/instances_val2017.json').read_text())
extended = copy.deepcopy(original)
extended['info'] = {}
lookup = {im['id']: im for im in original['images']}
ids = {a['image_id'] for a in original['annotations'] if a['category_id'] == 1}
for image_id in sorted(ids):
    record = copy.deepcopy(lookup[image_id])
    record['id'] += 1000000
    record['width'] = round(record['width'] * 16/9)
    extended['images'].append(record)
for a in original['annotations']:
    if a['image_id'] in ids:
        ann = copy.deepcopy(a)
        ann['id'] += 1000000
        ann['image_id'] += 1000000
        w = lookup[a['image_id']]['width']
        scale = round(w * 16/9) / w
        ann['bbox'][0] *= scale
        ann['bbox'][2] *= scale
        ann['area'] *= scale
        extended['annotations'].append(ann)
gt = COCO()
gt.dataset = extended
gt.createIndex()
options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
session = ort.InferenceSession(str(model), options, providers=['CPUExecutionProvider'])


class CachedSession:
    def __init__(self):
        self.cache = {}

    def run(self, outputs, feeds):
        tensor = next(iter(feeds.values()))
        key = hashlib.sha256(tensor.tobytes()).digest()
        if key not in self.cache:
            self.cache[key] = session.run(outputs, feeds)
        return self.cache[key]


predictions = {mode: [] for mode in ('letterbox', 'stretch', 'dual')}
for index, record in enumerate(extended['images']):
    image_id = record['id']
    source = lookup[image_id % 1000000]
    im = cv2.imread(str(data / 'val2017' / source['file_name']))
    if image_id >= 1000000:
        im = cv2.resize(im, (record['width'], record['height']))
    cached = CachedSession()
    for mode in predictions:
        for a, b, x, y, score, label in infer_full_frame(cached, im, mode=mode):
            predictions[mode].append({'image_id': image_id, 'category_id': label,
                                      'bbox': [a, b, x-a, y-b], 'score': score})
    if index % 100 == 0:
        print('Development', index, '/', len(extended['images']), flush=True)
report = {'onnx_sha256': hashlib.sha256(model.read_bytes()).hexdigest(),
          'normal_development_images': len(original['images']),
          'synthetic_wide_development_images': len(ids), 'modes': {}}
for mode, rows in predictions.items():
    report['modes'][mode] = {}
    for subset, image_ids in (('normal', sorted(lookup)), ('wide', sorted(i for i in gt.imgs if i >= 1000000))):
        with contextlib.redirect_stdout(io.StringIO()):
            ev = COCOeval(gt, gt.loadRes(rows), 'bbox')
            ev.params.imgIds = image_ids
            ev.params.iouThrs = np.array([.5])
            ev.evaluate()
            ev.accumulate()
        values = {}
        for index, cat in enumerate(ev.params.catIds):
            p = ev.eval['precision'][0, :, index, 0, -1]
            p = p[p >= 0]
            values[gt.cats[cat]['name']] = float(p.mean()) if len(p) else None
        report['modes'][mode][subset] = values
out = Path('/tmp/medimotion-work/results') / f'{kind}-onnx-development.json'
out.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
