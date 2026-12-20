"""Read-only comparison of existing MediMotion variants using installed board packages.

Accuracy: COCO AP50 for each declared class, with the existing .05 score floor.
FPS: preprocessing + all network calls + postprocessing, excluding image/video IO,
metric computation, UI rendering, streaming and IMU processing. No installation.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    out = {'platform': platform.platform(), 'python': platform.python_version(),
           'numpy': np.__version__, 'opencv': cv2.__version__, 'onnxruntime': ort.__version__,
           'loadavg': list(os.getloadavg())}
    for path, key in (('/sys/class/thermal/thermal_zone0/temp', 'thermal_zone0_raw'),
                      ('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq', 'cpu0_khz')):
        if Path(path).exists():
            out[key] = Path(path).read_text().strip()
    return out


def evaluate(gt, predictions, ids=None, cats=None):
    gt.dataset.setdefault('info', {})
    with contextlib.redirect_stdout(io.StringIO()):
        if predictions:
            dt = gt.loadRes(predictions)
        else:
            dt = COCO()
            dt.dataset = {**gt.dataset, 'annotations': []}
            dt.createIndex()
        ev = COCOeval(gt, dt, 'bbox')
        ev.params.iouThrs = np.array([.50])
        if ids is not None:
            ev.params.imgIds = ids
        if cats is not None:
            ev.params.catIds = cats
        ev.evaluate()
        ev.accumulate()
    result = {}
    for index, cat in enumerate(ev.params.catIds):
        precision = ev.eval['precision'][0, :, index, 0, -1]
        precision = precision[precision >= 0]
        tp = fp = n_gt = 0
        for entry in ev.evalImgs:
            if entry is None or entry['category_id'] != cat or entry['aRng'] != ev.params.areaRng[0]:
                continue
            usable = (np.asarray(entry['dtScores']) >= .30) & ~entry['dtIgnore'][0]
            tp += int(np.sum(usable & (entry['dtMatches'][0] > 0)))
            fp += int(np.sum(usable & (entry['dtMatches'][0] == 0)))
            n_gt += int(np.sum(~np.asarray(entry['gtIgnore'], dtype=bool)))
        name = gt.cats[cat]['name']
        result[name] = {'AP50': float(precision.mean()) if precision.size else None,
                        'precision_at_0_30': tp/(tp+fp) if tp+fp else None,
                        'recall_at_0_30': tp/n_gt if n_gt else None,
                        'tp_at_0_30': tp, 'fp_at_0_30': fp, 'ground_truth_boxes': n_gt,
                        'positive_images': len(gt.getImgIds(imgIds=ev.params.imgIds, catIds=[cat]))}
    road = [result[n]['AP50'] for n in ('cukur', 'kasis') if n in result]
    return {'classes': result, 'road_mAP50': float(np.mean(road))
            if len(road) == 2 and all(v is not None for v in road) else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--team', type=Path, required=True)
    parser.add_argument('--variant', choices=('main', 'kasis'), required=True)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--video-frames', type=int, default=180)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.team / 'src'))
    from degerlendir import TidlDetector
    from yolox_algilayici import on_isleme
    if args.variant == 'kasis':
        from tam_kare import infer_full_frame
    model = TidlDetector()
    model_sha = {p.relative_to(args.team).as_posix(): digest(p) for p in (
        args.team / 'model/yolox/medimotion_yolox_nano_lite.onnx',
        args.team / 'model/yolox/artifacts/subgraph_0_tidl_net.bin',
        args.team / 'src/degerlendir_tam.py')}

    def infer(image):
        if args.variant == 'kasis':
            return infer_full_frame(model, image, model.input_name, score_threshold=.05)
        tensor, _ = on_isleme(image, giris_tipi='tensor(float)')
        raw = model.run(None, {model.input_name: tensor})[0]
        ratio = 416/max(image.shape[:2])
        return [[float(v/ratio) for v in row[:4]] + [float(row[4]), int(row[5])]
                for row in np.asarray(raw).reshape(-1, 6)
                if int(row[5]) in (0, 1, 2) and row[4] >= .05]

    def warm(image):
        for _ in range(3):
            infer(image)
        model.calls = 0

    def speed(times):
        return {'fps': 1000/float(np.mean(times)), 'mean_ms': float(np.mean(times)),
                'p95_ms': float(np.percentile(times, 95)), 'frames': len(times),
                'verified_tidl_calls': model.calls}

    summary = {'variant': args.variant, 'team': str(args.team), 'environment_before': environment(),
               'model_sha256': model_sha, 'score_floor': .05, 'iou': .5,
               'warmup_frames': 3, 'datasets': {}}
    for label, folder in (('corpus666', args.corpus), ('pilot8', args.pilot)):
        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO(str(folder / 'annotations.json'))
        names = {c['name']: i for i, c in gt.cats.items()}
        predictions, times, details = [], [], []
        image_hash = hashlib.sha256()
        for i, (image_id, record) in enumerate(sorted(gt.imgs.items())):
            path = folder / 'images' / record['file_name']
            image_hash.update(hashlib.sha256(path.read_bytes()).digest())
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(path)
            if not times:
                warm(image)
            before_calls = model.calls
            start = perf_counter()
            rows = infer(image)
            for x1, y1, x2, y2, score, cls in rows:
                class_name = ('cukur', 'kasis', 'arac')[cls]
                if class_name in names:
                    predictions.append({'image_id': image_id, 'category_id': names[class_name],
                                        'bbox': [x1, y1, x2-x1, y2-y1], 'score': score})
            elapsed = (perf_counter()-start)*1000
            times.append(elapsed)
            details.append({'image_id': image_id, 'name': record['file_name'], 'width': image.shape[1],
                            'height': image.shape[0], 'ms': elapsed,
                            'tidl_calls': model.calls-before_calls})
            if i % 200 == 0:
                print(args.variant, label, i, flush=True)
        metrics = evaluate(gt, predictions)
        conditioned = {}
        for cat in gt.cats:
            positive_ids = gt.getImgIds(catIds=[cat])
            if positive_ids:
                conditioned[gt.cats[cat]['name']] = evaluate(gt, predictions, positive_ids, [cat])['classes'][gt.cats[cat]['name']]
        empty_ids = [image_id for image_id in gt.imgs if not gt.getAnnIds(imgIds=[image_id])]
        negative_rows = [p for p in predictions if p['image_id'] in empty_ids and p['score'] >= .30]
        summary['datasets'][label] = {**speed(times), **metrics,
            'class_positive_images_only_diagnostic': conditioned,
            'explicit_negative_images': len(empty_ids), 'detections_on_negatives_at_0_30': len(negative_rows),
            'labels_sha256': digest(folder / 'annotations.json'),
            'ordered_image_content_digest': image_hash.hexdigest()}
        (args.out / f'{label}-predictions.json').write_text(json.dumps(predictions))
        (args.out / f'{label}-frames.json').write_text(json.dumps(details))

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise ValueError(args.video)
    times, decode_times, frame_info = [], [], []
    content = hashlib.sha256()
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    for index in range(args.video_frames):
        start_read = perf_counter()
        ok, image = cap.read()
        decode_times.append((perf_counter()-start_read)*1000)
        if not ok:
            decode_times.pop()
            break
        content.update(hashlib.sha256(image.tobytes()).digest())
        if not times:
            warm(image)
        start = perf_counter()
        rows = infer(image)
        times.append((perf_counter()-start)*1000)
        frame_info.append({'frame': index, 'width': image.shape[1], 'height': image.shape[0],
                           'detections': len(rows), 'ms': times[-1]})
    cap.release()
    summary['datasets']['video180'] = {**speed(times), 'source_video_sha256': digest(args.video),
        'decoded_frame_content_digest': content.hexdigest(), 'source_fps': source_fps,
        'mean_decode_ms': float(np.mean(decode_times)),
        'fps_including_decode': 1000/float(np.mean(np.asarray(times)+np.asarray(decode_times))),
        'accuracy': None, 'reason': 'Video has no independent ground-truth boxes.'}
    (args.out / 'video-frames.json').write_text(json.dumps(frame_info))
    summary['environment_after'] = environment()
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print('COMPLETE', str(args.out), flush=True)


if __name__ == '__main__':
    main()
