#!/usr/bin/env python3
"""Runs the QR detector over test-seti/ and writes sonuc.json (called by ../degerlendir.sh).

test-seti/ layout (competition object detection format):
  siniflar.txt            one class per line ("qr")
  goruntuler/<ad>.jpg     images
  etiketler/<ad>.txt      YOLO labels: cls xc yc w h (0-1), empty file = no QR

Metrics: mAP@0.5 (main), mAP@0.5:0.95, precision/recall at --conf, FPS and latency.
Latency = one image through preprocessing + model + postprocessing (image already in memory).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from qr_model import Detector, to_image_boxes

IMAGE_EXT = (".jpg", ".jpeg", ".png")
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)      # COCO-style 101-point interpolation
WARMUP = 5


def load_test_set(root):
    """Images and YOLO labels; stops with a clear message on a malformed test set."""
    if not (root / "goruntuler").is_dir():
        sys.exit(f"HATA: {root}/goruntuler/ yok")
    images = sorted(p for p in (root / "goruntuler").iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not images:
        sys.exit(f"HATA: {root}/goruntuler/ altinda goruntu yok")
    gts = {}
    for img in images:
        lbl = root / "etiketler" / (img.stem + ".txt")
        rows = [l.split() for l in lbl.read_text().splitlines() if l.strip()] if lbl.is_file() else []
        for r in rows:
            if len(r) != 5 or r[0] != "0":
                sys.exit(f"HATA: {lbl}: 'cls xc yc w h' bekleniyordu (tek sinif, cls=0): {' '.join(r)}")
        gts[img.stem] = np.array([[float(v) for v in r[1:5]] for r in rows], np.float64).reshape(-1, 4)
    return images, gts


def yolo_to_xyxy(norm, w, h):
    xc, yc, bw, bh = norm.T
    return np.stack([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h], 1)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def match(dets, scores, gts, thr):
    """Greedy by score (COCO rule): True for each detection that hits an unused ground truth."""
    order = np.argsort(-scores)
    ious = iou_matrix(dets[order], gts)
    used, tp = np.zeros(len(gts), bool), np.zeros(len(dets), bool)
    for k, i in enumerate(order):
        if len(gts) == 0:
            break
        cand = np.where(~used, ious[k], -1)
        j = int(cand.argmax())
        if cand[j] >= thr:
            used[j], tp[i] = True, True
    return tp


def average_precision(scores, tp, n_gt):
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    tp = tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    precision = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def evaluate(results, gts_px, conf):
    n_gt = sum(len(g) for g in gts_px.values())
    scores = np.concatenate([r[1] for r in results.values()]) if results else np.zeros(0)
    aps = []
    for thr in IOU_THRESHOLDS:
        tp = np.concatenate([match(results[k][0], results[k][1], gts_px[k], thr) for k in results])
        aps.append(average_precision(scores, tp, n_gt))
    tp50 = np.concatenate([match(results[k][0], results[k][1], gts_px[k], 0.5) for k in results])
    keep = scores >= conf
    n_tp = int(tp50[keep].sum())
    precision = n_tp / max(int(keep.sum()), 1)
    recall = n_tp / max(n_gt, 1)
    return {"map50": aps[0], "map50_95": float(np.mean(aps)), "precision": precision, "recall": recall, "n_gt": n_gt}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-seti", required=True, type=Path)
    p.add_argument("--sonuc", required=True, type=Path, help="sonuc.json path")
    p.add_argument("--conf", type=float, default=0.5, help="score threshold for precision/recall")
    p.add_argument("--cpu", action="store_true", help="no accelerator, ONNX on the A53 cores (comparison)")
    a = p.parse_args()

    images, gts_norm = load_test_set(a.test_seti)
    det = Detector(cpu=a.cpu)

    for img in images[:WARMUP]:                 # first runs include TIDL/ORT setup
        x, _ = det.prepare(cv2.imread(str(img)))
        det.infer(x)

    results, gts_px, latency, model_ms = {}, {}, [], []
    for img in images:
        bgr = cv2.imread(str(img))
        if bgr is None:
            sys.exit(f"okunamadi: {img}")
        h, w = bgr.shape[:2]
        t0 = time.perf_counter()
        x, r = det.prepare(bgr)
        t1 = time.perf_counter()
        dets = det.infer(x)
        t2 = time.perf_counter()
        boxes, scores = to_image_boxes(dets, r, w, h, 0.0)
        latency.append((time.perf_counter() - t0) * 1000)
        model_ms.append((t2 - t1) * 1000)
        results[img.stem] = (boxes.astype(np.float64), scores)
        gts_px[img.stem] = yolo_to_xyxy(gts_norm[img.stem], w, h)

    m = evaluate(results, gts_px, a.conf)
    lat = np.array(latency)
    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(m["map50"], 4),
        "fps": round(1000 / lat.mean(), 2),
        "gecikme_ort_ms": round(float(lat.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(lat, 95)), 2),
        "ornek_sayisi": len(images),
        "ek_metrikler": {
            "mAP@0.5:0.95": round(m["map50_95"], 4),
            f"precision@{a.conf}": round(m["precision"], 4),
            f"recall@{a.conf}": round(m["recall"], 4),
            "model_gecikme_ort_ms": round(float(np.mean(model_ms)), 2),
            "qr_sayisi": m["n_gt"],
        },
    }

    a.sonuc.parent.mkdir(parents=True, exist_ok=True)
    a.sonuc.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
