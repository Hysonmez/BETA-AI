#!/usr/bin/env python3
"""
SigmaFOD-TileNPU — Cevrimdisi (unshare --net) test-seti/ degerlendirme betigi.
Resmi YOLO formatindaki test-seti/ uzerinde saf NumPy ile mAP@0.5, mAP@0.5:0.95,
precision, recall, small_object_recall, FPS ve p95 gecikme hesaplayip sonuc.json yazar.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from tiled_infer import Detection, DualC7xTiledDetector


def load_classes(test_dir: Path) -> List[str]:
    cls_file = test_dir / "siniflar.txt"
    if not cls_file.exists():
        raise FileNotFoundError(f"siniflar.txt bulunamadi: {cls_file}")
    return [line.strip() for line in cls_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_yolo_gt(label_path: Path, width: int, height: int) -> np.ndarray:
    """YOLO etiket dosyasini [M, 5] -> (x1, y1, x2, y2, class_id) piksel formatina cevirir."""
    if not label_path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = (cx - bw * 0.5) * width
        y1 = (cy - bh * 0.5) * height
        x2 = (cx + bw * 0.5) * width
        y2 = (cy + bh * 0.5) * height
        rows.append([x1, y1, x2, y2, float(cls_id)])
    if not rows:
        return np.zeros((0, 5), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if boxes_a.shape[0] == 0 or boxes_b.shape[0] == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)
    xx1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    yy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xx2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    yy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


def compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO 101-noktali enterpolasyonlu Average Precision (AP)."""
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    recall_points = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(mrec, recall_points, side="left")
    idx = np.clip(idx, 0, mpre.size - 1)
    return float(np.mean(mpre[idx]))


def evaluate_predictions(
    all_preds: List[List[Detection]],
    all_gts: List[np.ndarray],
    num_classes: int,
    iou_thresholds: np.ndarray,
    small_area_px: float = 32.0 * 32.0,
) -> Dict[str, float]:
    aps_per_thresh = []
    prec_at_50 = 0.0
    rec_at_50 = 0.0
    small_tp = 0
    small_total = 0

    for t_idx, iou_thr in enumerate(iou_thresholds):
        class_aps = []
        total_tp = 0
        total_fp = 0
        total_gt = 0

        for cls_id in range(num_classes):
            pred_records: List[Tuple[float, int, np.ndarray]] = []
            gt_by_img: Dict[int, np.ndarray] = {}
            gt_matched: Dict[int, np.ndarray] = {}
            cls_gt_count = 0

            for img_idx, (preds, gt) in enumerate(zip(all_preds, all_gts)):
                cls_gt = gt[gt[:, 4].astype(np.int32) == cls_id][:, :4] if gt.shape[0] > 0 else np.zeros((0, 4))
                gt_by_img[img_idx] = cls_gt
                gt_matched[img_idx] = np.zeros(cls_gt.shape[0], dtype=bool)
                cls_gt_count += cls_gt.shape[0]

                for d in preds:
                    if d.class_id == cls_id:
                        pred_records.append((d.score, img_idx, np.array([d.x1, d.y1, d.x2, d.y2], dtype=np.float32)))

            if cls_gt_count == 0:
                continue

            total_gt += cls_gt_count
            pred_records.sort(key=lambda r: r[0], reverse=True)
            tp = np.zeros(len(pred_records), dtype=np.float32)
            fp = np.zeros(len(pred_records), dtype=np.float32)

            for p_idx, (_, img_idx, pbox) in enumerate(pred_records):
                gboxes = gt_by_img[img_idx]
                if gboxes.shape[0] == 0:
                    fp[p_idx] = 1.0
                    continue
                ious = compute_iou_matrix(pbox[None, :], gboxes)[0]
                best_j = int(np.argmax(ious))
                if ious[best_j] >= iou_thr and not gt_matched[img_idx][best_j]:
                    tp[p_idx] = 1.0
                    gt_matched[img_idx][best_j] = True
                else:
                    fp[p_idx] = 1.0

            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            recalls = cum_tp / float(cls_gt_count)
            precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-6)
            class_aps.append(compute_ap_101(recalls, precisions))

            total_tp += int(tp.sum())
            total_fp += int(fp.sum())

            if t_idx == 0:
                for img_idx, gboxes in gt_by_img.items():
                    if gboxes.shape[0] == 0:
                        continue
                    areas = (gboxes[:, 2] - gboxes[:, 0]) * (gboxes[:, 3] - gboxes[:, 1])
                    small_mask = areas <= small_area_px
                    small_total += int(small_mask.sum())
                    small_tp += int((small_mask & gt_matched[img_idx]).sum())

        mean_ap = float(np.mean(class_aps)) if class_aps else 0.0
        aps_per_thresh.append(mean_ap)
        if t_idx == 0:
            prec_at_50 = total_tp / max(total_tp + total_fp, 1)
            rec_at_50 = total_tp / max(total_gt, 1)

    small_recall = small_tp / max(small_total, 1) if small_total > 0 else rec_at_50
    return {
        "mAP@0.5": round(float(aps_per_thresh[0]), 4),
        "mAP@0.5:0.95": round(float(np.mean(aps_per_thresh)), 4),
        "precision": round(float(prec_at_50), 4),
        "recall": round(float(rec_at_50), 4),
        "small_object_recall": round(float(small_recall), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SigmaFOD-TileNPU offline test-seti degerlendirici")
    parser.add_argument("--test-seti", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--sonuc", type=Path, required=True)
    parser.add_argument("--provider", choices=["tidl", "cpu"], default="tidl")
    parser.add_argument("--input-size", type=int, default=416)
    parser.add_argument("--overlap", type=float, default=0.20)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--single-frame", action="store_true", help="Ablasyon icin tek-kare 416x416 modu")
    parser.add_argument("--single-core", action="store_true", help="Yalnizca C7x Core-1 kullan")
    parser.add_argument("--debug-level", type=int, default=0)
    args = parser.parse_args()

    classes = load_classes(args.test_seti)
    img_dir = args.test_seti / "goruntuler"
    lbl_dir = args.test_seti / "etiketler"
    image_paths = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    if not image_paths:
        raise RuntimeError(f"test-seti/goruntuler icinde goruntu bulunamadi: {img_dir}")

    onnx_candidates = sorted(args.model_dir.glob("*.onnx"))
    if not onnx_candidates:
        raise FileNotFoundError(f"model/ altinda .onnx dosyasi bulunamadi: {args.model_dir}")
    onnx_path = onnx_candidates[0]
    artifacts_dir = args.model_dir / "artifacts"

    detector = DualC7xTiledDetector(
        onnx_path=onnx_path,
        artifacts_dir=artifacts_dir,
        input_size=args.input_size,
        provider=args.provider,
        conf_thresh=args.conf,
        overlap=args.overlap,
        dual_core=not args.single_core,
        debug_level=args.debug_level,
    )

    try:
        # Warmup (5 kare)
        warmup_img = cv2.imread(str(image_paths[0]))
        for _ in range(min(5, len(image_paths))):
            if args.single_frame:
                detector.detect_single_frame(warmup_img)
            else:
                detector.detect_tiled(warmup_img)

        all_preds: List[List[Detection]] = []
        all_gts: List[np.ndarray] = []
        latencies_ms: List[float] = []

        for img_path in image_paths:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            gt = load_yolo_gt(lbl_dir / f"{img_path.stem}.txt", w, h)

            t0 = time.perf_counter()
            if args.single_frame:
                preds = detector.detect_single_frame(img)
            else:
                preds = detector.detect_tiled(img)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            latencies_ms.append(dt_ms)
            all_preds.append(preds)
            all_gts.append(gt)
    finally:
        detector.close()

    iou_thresholds = np.linspace(0.50, 0.95, 10)
    metrics = evaluate_predictions(all_preds, all_gts, len(classes), iou_thresholds)

    mean_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / max(mean_ms, 1e-3)

    payload = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": metrics["mAP@0.5"],
        "fps": round(fps, 2),
        "gecikme_ort_ms": round(mean_ms, 2),
        "gecikme_p95_ms": round(p95_ms, 2),
        "ornek_sayisi": len(all_preds),
        "ek_metrikler": {
            "mAP@0.5:0.95": metrics["mAP@0.5:0.95"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "small_object_recall": metrics["small_object_recall"],
        },
    }

    # Tum sayisal degerlerin sonlu oldugunu dogrula
    for k in ("metrik_degeri", "fps", "gecikme_ort_ms", "gecikme_p95_ms"):
        if not math.isfinite(float(payload[k])):
            raise ValueError(f"Gecersiz sonuc alani {k}={payload[k]}")

    args.sonuc.parent.mkdir(parents=True, exist_ok=True)
    args.sonuc.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
