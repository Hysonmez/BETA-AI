"""Run the four-class Colab ONNX file against held-out images on CPU."""
import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import onnxruntime as ort


def detect(session, image, threshold):
    h, w = image.shape[:2]
    _, _, size, width = session.get_inputs()[0].shape
    if not isinstance(size, int) or size != width:
        raise ValueError("Detector must have a fixed square input")
    ratio = size / max(h, w)
    nw, nh = round(w * ratio), round(h * ratio)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    square = np.full((size, size, 3), 114, np.uint8)
    square[dy:dy+nh, dx:dx+nw] = cv2.resize(image, (nw, nh))
    x = square[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
    pred = session.run(None, {session.get_inputs()[0].name: x})[0][0].T
    if pred.shape[1] != 8 or not np.isfinite(pred).all():
        raise ValueError('Unexpected ONNX output')
    classes = pred[:, 4:].argmax(1)
    scores = pred[:, 4:].max(1)
    for label in range(4):
        mask = (scores >= threshold) & (classes == label)
        if not mask.any():
            continue
        rects = pred[mask, :4].copy()
        rects[:, :2] -= rects[:, 2:] / 2
        rects[:, :2] -= (dx, dy)
        rects /= ratio
        conf = scores[mask]
        keep = cv2.dnn.NMSBoxes(rects.tolist(), conf.tolist(), threshold, 0.7)
        for i in np.asarray(keep).flatten():
            yield label, float(conf[i]), rects[i].tolist()


def iou(r, t):
    a, b, w, h = r
    c, d, k, l = t
    inter = max(0, min(a + w, c + k) - max(a, c)) * max(0, min(b + h, d + l) - max(b, d))
    return inter / (w * h + k * l - inter)


def check(model, dataset, threshold):
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model), cfg, providers=['CPUExecutionProvider'])
    counts = Counter()
    labels = ['oil', 'discoloration', 'hole', 'scratch']
    totals = [Counter(actual=0, predicted=0, matched=0) for _ in labels]
    with ZipFile(dataset) as z:
        for path in sorted(z.namelist()):
            if not path.startswith('images/test/') or not path.endswith('.jpg'):
                continue
            image = cv2.imdecode(np.frombuffer(z.read(path), np.uint8), cv2.IMREAD_COLOR)
            marks = z.read(path.replace('images/', 'labels/').replace('.jpg', '.txt')).strip()
            preds = list(detect(session, image, threshold))
            counts['images'] += 1
            counts['boxes'] += len(preds)
            counts[('defect' if marks else 'clean') + ('_alert' if preds else '_silent')] += 1
            h, w = image.shape[:2]
            targets = []
            for line in marks.splitlines():
                cls, x, y, bw, bh = map(float, line.split())
                targets.append((int(cls), [(x-bw/2)*w, (y-bh/2)*h, bw*w, bh*h]))
                totals[int(cls)]['actual'] += 1
            matched = False
            for cls, _, box in sorted(preds, key=lambda x: -x[1]):
                totals[cls]['predicted'] += 1
                score, index = max(((iou(box, t), j) for j, (cat, t) in enumerate(targets)
                                    if cat == cls), default=(0, None))
                if score >= 0.5:
                    targets.pop(index)
                    matched = True
                    totals[cls]['matched'] += 1
            counts['frames_correct_location_and_type'] += int(matched)
    if not counts['images']:
        raise ValueError('No test images')
    return dict(conf=threshold, iou=0.5, frames=counts, classes=dict(zip(labels, totals)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--threshold', type=float, default=0.25)
    options = parser.parse_args()
    print(json.dumps(check(options.model, options.dataset, options.threshold), indent=2))
