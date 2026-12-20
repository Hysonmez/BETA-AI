"""Select preprocessing on development data; never reads the jury pilot or test666."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys

os.environ['MM_DATA'] = '/tmp/medimotion-data/improved-coco'
sys.path.insert(0, '/tmp/medimotion-edgeai-yolox')
sys.path.insert(0, '/tmp/medimotion-work/checkout/takimlar/medimotion/training')
import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from yolox.utils import postprocess
from yolox_kasis_exp import Exp

torch.set_num_threads(1)
cv2.setNumThreads(0)
kind = sys.argv[1]
checkpoint = (Path('/tmp/medimotion-work/training-source/export-paket/best_ckpt.pth') if kind == 'baseline'
              else Path('/tmp/medimotion-training-output/medimotion_kasis_v2/best_ckpt.pth'))
model = Exp().get_model()
model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model'], strict=True)
model.cuda().half().eval()
data = Path(os.environ['MM_DATA'])
gt_data = json.loads((data / 'annotations/instances_val2017.json').read_text())
gt_data['info'] = {}
extended = copy.deepcopy(gt_data)
lookup = {im['id']: im for im in gt_data['images']}
bump_ids = {a['image_id'] for a in gt_data['annotations'] if a['category_id'] == 1}
for image_id in sorted(bump_ids):
    im = copy.deepcopy(lookup[image_id])
    im['id'] += 1000000
    im['width'] = round(im['width'] * 16 / 9)
    extended['images'].append(im)
for a in gt_data['annotations']:
    if a['image_id'] in bump_ids:
        ann = copy.deepcopy(a)
        ann['id'] += 1000000
        ann['image_id'] += 1000000
        old_w = lookup[a['image_id']]['width']
        ratio = round(old_w * 16 / 9) / old_w
        ann['bbox'][0] *= ratio
        ann['bbox'][2] *= ratio
        ann['area'] *= ratio
        extended['annotations'].append(ann)
gt = COCO()
gt.dataset = extended
gt.createIndex()
predictions = {mode: [] for mode in ('letterbox', 'stretch', 'dual')}
batch, metadata = [], []
all_rows = {}


def flush():
    if not batch:
        return
    with torch.inference_mode():
        raw = model(torch.from_numpy(np.stack(batch)).cuda().half())
        results = postprocess(raw, 3, conf_thre=.01, nms_thre=.65)
    for meta, result in zip(metadata, results):
        image_id, view, sx, sy, w, h = meta
        rows = torch.zeros((0, 6))
        if result is not None:
            result = result.detach().float().cpu()
            result[:, [0, 2]] /= sx
            result[:, [1, 3]] /= sy
            result[:, [0, 2]] = result[:, [0, 2]].clamp(0, w)
            result[:, [1, 3]] = result[:, [1, 3]].clamp(0, h)
            rows = torch.cat((result[:, :4], (result[:, 4] * result[:, 5])[:, None], result[:, 6:7]), dim=1)
            rows = rows[(rows[:, 4] >= .05) & (rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1])]
        all_rows.setdefault(image_id, {})[view] = rows
    batch.clear()
    metadata.clear()


for record in extended['images']:
    image_id = record['id']
    source = lookup[image_id % 1000000]
    im = cv2.imread(str(data / 'val2017' / source['file_name']))
    if image_id >= 1000000:
        im = cv2.resize(im, (record['width'], record['height']))
    h, w = im.shape[:2]
    ratio = 416 / max(h, w)
    for view in ('letterbox', 'stretch'):
        if view == 'letterbox':
            tensor = np.full((416, 416, 3), 114, np.uint8)
            resized = cv2.resize(im, (int(w * ratio), int(h * ratio)))
            tensor[:resized.shape[0], :resized.shape[1]] = resized
            sx = sy = ratio
        else:
            tensor = cv2.resize(im, (416, 416))
            sx, sy = 416 / w, 416 / h
        batch.append(np.ascontiguousarray(tensor.transpose(2, 0, 1), dtype=np.float32))
        metadata.append((image_id, view, sx, sy, w, h))
        if len(batch) == 16:
            flush()
flush()

for image_id, views in all_rows.items():
    views['dual'] = torch.cat((views['letterbox'], views['stretch']))
    rows = views['dual']
    if len(rows):
        views['dual'] = rows[batched_nms(rows[:, :4], rows[:, 4], rows[:, 5], .65)]
    for mode, rows in views.items():
        for a, b, x, y, score, label in rows.tolist():
            predictions[mode].append({'image_id': image_id, 'category_id': int(label),
                                      'bbox': [a, b, x-a, y-b], 'score': score})
report = {'checkpoint': str(checkpoint), 'development_only': True,
          'synthetic_wide_validation_images': len(bump_ids), 'modes': {}}
for mode, rows in predictions.items():
    report['modes'][mode] = {}
    for subset, image_ids in (('normal', sorted(lookup)), ('wide', sorted(i for i in gt.imgs if i >= 1000000))):
        with contextlib.redirect_stdout(io.StringIO()):
            ev = COCOeval(gt, gt.loadRes(rows), 'bbox')
            ev.params.imgIds = image_ids
            ev.params.iouThrs = np.array([.5])
            ev.evaluate()
            ev.accumulate()
        scores = {}
        for i, cat in enumerate(ev.params.catIds):
            p = ev.eval['precision'][0, :, i, 0, -1]
            p = p[p >= 0]
            scores[gt.cats[cat]['name']] = float(p.mean()) if len(p) else None
        report['modes'][mode][subset] = scores
out = Path('/tmp/medimotion-work/results') / f'{kind}-development-views.json'
out.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
