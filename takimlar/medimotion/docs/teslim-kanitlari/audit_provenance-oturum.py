"""Audit the notebook's reconstructed original splits; no model training."""
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

work = Path('/tmp/medimotion-work')
raw = Path('/tmp/medimotion-data')
spec = importlib.util.spec_from_file_location('data_builder', work / 'checkout/takimlar/medimotion/training/veri_hazirla.py')
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
records = b.voc_xml_oku(raw / 'rdd2022_acik', {'D40': 'cukur'}, 'voc_0')
records += b.coco_oku(raw / 'coco/annotations/instances_val2017.json', raw / 'coco/val2017',
                     dict.fromkeys(('car', 'motorcycle', 'bus', 'truck'), 'arac'), 'coco_0', 2500, 42)
records += b.yolo_oku(raw / 'speed-bump-v3', {'0': 'kasis'}, 'yolo_0')
splits = b.bolumle(records, .15, .10, 42)
counts = {k: len(v) for k, v in splits.items()}
assert counts == {'train': 4984, 'val': 996, 'test': 666}, counts
train_bytes = {hashlib.sha256(r['gorsel'].read_bytes()).hexdigest() for r in splits['train']}
test_bytes = [hashlib.sha256(r['gorsel'].read_bytes()).hexdigest() for r in splits['test']]
exact = [str(r['gorsel']) for r, digest in zip(splits['test'], test_bytes) if digest in train_bytes]


def thumb(path):
    image = cv2.imread(str(path))
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (64, 64)).astype(np.float32)


train_by_name = defaultdict(list)
for r in splits['train']:
    if r['grup'].startswith('yolo'):
        train_by_name[r['gorsel'].name.split('.rf.')[0]].append(r['gorsel'])
possible, strong = [], []
cache = {}
for r in splits['test']:
    if not r['grup'].startswith('yolo'):
        continue
    path = r['gorsel']
    candidates = train_by_name.get(path.name.split('.rf.')[0], [])
    if not candidates:
        continue
    possible.append(str(path))
    a = thumb(path)
    best = None
    for other in candidates:
        if other not in cache:
            cache[other] = thumb(other)
        for flip in (False, True):
            t = np.fliplr(cache[other]) if flip else cache[other]
            mse = float(np.mean((a-t)**2))
            if best is None or mse < best['thumbnail_mse']:
                best = {'test': str(path), 'train': str(other), 'horizontal_flip': flip,
                        'thumbnail_mse': mse}
    # High visual similarity after resizing, with matching source filename.
    # This is a diagnostic, not a proof that every candidate is a duplicate.
    if best['thumbnail_mse'] <= 20:
        strong.append(best)
report = {'reconstructed_notebook_split_counts': counts,
          'test_images_byte_identical_to_reconstructed_training': len(exact),
          'exact_training_overlap_paths': exact,
          'speed_bump_test_images_with_matching_training_source_names': len(possible),
          'matching_training_source_name_test_paths': possible,
          'speed_bump_strong_thumbnail_matches_mse_at_most_20': len(strong),
          'strong_thumbnail_match_examples': strong,
          'limits': 'Reconstructed from supplied notebook/source archive; matching names alone do not prove duplicate identity. Both checkpoints inherit the original model. Neither this corpus nor development data proves independent field generalization.'}
excluded_paths = set(exact) | set(possible)
clean = [r for r in splits['test'] if str(r['gorsel']) not in excluded_paths]
report['source_separation_diagnostic'] = {
    'policy': 'Exclude reconstructed original training byte matches and Roboflow source-name collisions; no raw data or model changes.',
    'images': len(clean),
    'class_positive_images': dict(Counter(name for r in clean for name in {box['sinif'] for box in r['kutular']})),
    'class_boxes': dict(Counter(box['sinif'] for r in clean for box in r['kutular'])),
    'allowed_image_content_sha256': [hashlib.sha256(r['gorsel'].read_bytes()).hexdigest() for r in clean],
    'limits': 'Conservative source-name grouping can remove unrelated same-name files; other near duplicates and scene correlation remain possible.'}
out = work / 'submission-review/provenance-audit.json'
out.write_text(json.dumps(report, indent=2))
print({k: v for k, v in report.items() if not isinstance(v, list)})
