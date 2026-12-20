"""Aggregate fixed ABBA runs and derive an overlap-reduced diagnostic subset."""
from pathlib import Path
import hashlib
import json
import statistics
from collections import Counter

import numpy as np
from pycocotools.coco import COCO
from benchmark import evaluate

root = Path(__file__).resolve().parent
data = root.parent / 'improvement-data/frozen-board-test666'
with (root / 'provenance-audit.json').open() as f:
    audit = json.load(f)
allowed = set(audit['source_separation_diagnostic']['allowed_image_content_sha256'])
gt = COCO(str(data / 'annotations.json'))
ids = [i for i, im in gt.imgs.items()
       if hashlib.sha256((data/'images'/im['file_name']).read_bytes()).hexdigest() in allowed]
runs = {}
for path in sorted((root/'board-results/measurements').glob('*/summary.json')):
    runs[path.parent.name] = json.loads(path.read_text())
assert set(runs) == {'main-1', 'main-2', 'kasis-1', 'kasis-2'}
for dataset in ('corpus666', 'pilot8', 'video180'):
    key = 'decoded_frame_content_digest' if dataset == 'video180' else 'ordered_image_content_digest'
    assert len({r['datasets'][dataset][key] for r in runs.values()}) == 1, dataset
    if dataset != 'video180':
        assert len({r['datasets'][dataset]['labels_sha256'] for r in runs.values()}) == 1

comparison = {'protocol': 'same installed board packages, isolated network, 3 warmup frames, serial main/kasis/kasis/main; no installation',
              'run_order': ['main-1', 'kasis-1', 'kasis-2', 'main-2'],
              'runs': {}, 'variants': {}, 'accuracy_repeated_exactly': True,
              'note': 'FPS is the common comparison harness processing rate, not streamed UI or camera-to-event throughput.'}
for name, run in runs.items():
    directory = root/'board-results/measurements'/name
    predictions = json.loads((directory/'corpus666-predictions.json').read_text())
    reduced = evaluate(gt, predictions, ids=ids)
    frames = json.loads((directory/'corpus666-frames.json').read_text())
    reduced_frames = [row for row in frames if row['image_id'] in ids]
    reduced.update(images=len(ids), fps_derived_from_recorded_frame_times=1000/np.mean([row['ms'] for row in reduced_frames]),
                   verified_tidl_calls=sum(row['tidl_calls'] for row in reduced_frames))
    run['datasets']['overlap_reduced_diagnostic'] = reduced
    comparison['runs'][name] = run
for variant in ('main', 'kasis'):
    pair = [runs[variant+'-1'], runs[variant+'-2']]
    result = {}
    for dataset in pair[0]['datasets']:
        rows = [p['datasets'][dataset] for p in pair]
        fps_key = 'fps_derived_from_recorded_frame_times' if dataset == 'overlap_reduced_diagnostic' else 'fps'
        if rows[0].get('classes') != rows[1].get('classes'):
            comparison['accuracy_repeated_exactly'] = False
        fps = [r[fps_key] for r in rows]
        result[dataset] = {'classes': rows[0].get('classes'), 'road_mAP50': rows[0].get('road_mAP50'),
                           'fps_mean': statistics.mean(fps), 'fps_min': min(fps), 'fps_max': max(fps),
                           'images_or_frames': rows[0].get('frames', rows[0].get('images')),
                           'verified_tidl_calls': [r['verified_tidl_calls'] for r in rows]}
        if dataset == 'video180':
            result[dataset].update(source_fps=rows[0]['source_fps'], accuracy=None)
        if dataset == 'pilot8':
            result[dataset]['detections_on_explicit_negatives_at_0_30'] = [r['detections_on_negatives_at_0_30'] for r in rows]
    comparison['variants'][variant] = result
comparison['overlap_reduced_diagnostic'] = {'images': len(ids),
    'classes_with_gt': dict(Counter(gt.cats[a['category_id']]['name'] for a in gt.dataset['annotations'] if a['image_id'] in ids)),
    'independent_field_test': False,
    'limits': audit['source_separation_diagnostic']['limits']}
(root/'comparison.json').write_text(json.dumps(comparison, indent=2))
for variant, datasets in comparison['variants'].items():
    print(variant)
    for name, data in datasets.items():
        print(name, 'n', data['images_or_frames'], 'road_mAP50', data['road_mAP50'],
              'FPS', round(data['fps_mean'],2),
              'classes', {k: v['AP50'] for k,v in (data['classes'] or {}).items()})
