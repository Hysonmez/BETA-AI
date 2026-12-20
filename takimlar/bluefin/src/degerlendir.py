import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape[1] - new_unpad[0]) / 2
    dh = (new_shape[0] - new_unpad[1]) / 2

    if (w, h) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


def xywh_to_xyxy(boxes):
    out = np.copy(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return out


def compute_iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / (area1 + area2 - inter + 1e-7)


def nms(boxes, scores, iou_thresh=0.45):
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        ious = compute_iou(boxes[i], boxes[order[1:]])
        inds = np.where(ious <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def postprocess(output, r, pad, orig_shape, conf_thresh=0.05, iou_thresh=0.45):
    preds = np.squeeze(output[0])
    if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
        preds = preds.T  # (8400, 5)

    scores = preds[:, 4]
    mask = scores >= conf_thresh
    preds = preds[mask]
    scores = scores[mask]

    if len(preds) == 0:
        return np.zeros((0, 4)), np.zeros((0,))

    boxes = xywh_to_xyxy(preds[:, :4])
    dw, dh = pad
    boxes[:, [0, 2]] -= dw
    boxes[:, [1, 3]] -= dh
    boxes /= r

    h, w = orig_shape
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)

    keep = nms(boxes, scores, iou_thresh=iou_thresh)
    return boxes[keep], scores[keep]


def load_gt_boxes(label_path, orig_shape):
    h, w = orig_shape
    if not label_path.exists():
        return np.zeros((0, 4))
    boxes = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h
            boxes.append([x1, y1, x2, y2])
    return np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4))


def compute_ap50(all_preds, all_gts, total_gt):
    if total_gt == 0:
        return 0.0, 0.0, 0.0
    if not all_preds:
        return 0.0, 0.0, 0.0

    all_preds.sort(key=lambda x: x[1], reverse=True)
    tp = np.zeros(len(all_preds))
    fp = np.zeros(len(all_preds))
    matched = {img_id: np.zeros(len(gts), dtype=bool) for img_id, gts in all_gts.items()}

    for i, (img_id, score, pbox) in enumerate(all_preds):
        gts = all_gts[img_id]
        if len(gts) == 0:
            fp[i] = 1
            continue
        ious = compute_iou(pbox, gts)
        best_idx = int(np.argmax(ious))
        if ious[best_idx] >= 0.5 and not matched[img_id][best_idx]:
            tp[i] = 1
            matched[img_id][best_idx] = True
        else:
            fp[i] = 1

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / (total_gt + 1e-7)
    precisions = tp_cum / (tp_cum + fp_cum + 1e-7)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    f1 = 2 * precisions * recalls / (precisions + recalls + 1e-7)
    best_i = int(np.argmax(f1))
    return ap, float(precisions[best_i]), float(recalls[best_i])


def create_session(model_path):
    available = ort.get_available_providers()
    providers = []
    if "TIDLExecutionProvider" in available:
        artifacts_dir = os.path.join(os.path.dirname(model_path), "tidl_artifacts")
        os.makedirs(artifacts_dir, exist_ok=True)
        providers.append((
            "TIDLExecutionProvider",
            {
                "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
                "artifacts_folder": artifacts_dir,
            },
        ))
    providers.append("CPUExecutionProvider")
    return ort.InferenceSession(model_path, providers=providers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--test-seti", required=True)
    parser.add_argument("--sonuc", required=True)
    args = parser.parse_args()

    test_dir = Path(args.test_seti)
    img_dir = test_dir / "images" if (test_dir / "images").exists() else test_dir
    lbl_dir = test_dir / "labels" if (test_dir / "labels").exists() else test_dir

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in exts])
    if not images:
        raise RuntimeError(f"Test görseli bulunamadı: {img_dir}")

    session = create_session(args.model)
    input_name = session.get_inputs()[0].name

    # Isınma (warmup)
    dummy = np.zeros((1, 3, 640, 640), dtype=np.float32)
    session.run(None, {input_name: dummy})

    latencies_ms = []
    all_preds = []
    all_gts = {}
    total_gt = 0

    for idx, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        orig_shape = img.shape[:2]
        inp, r, pad = letterbox(img, (640, 640))
        inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(inp, (2, 0, 1))[None, ...]

        t0 = time.perf_counter()
        out = session.run(None, {input_name: inp})
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

        pboxes, pscores = postprocess(out, r, pad, orig_shape)
        for box, score in zip(pboxes, pscores):
            all_preds.append((idx, float(score), box))

        gt_boxes = load_gt_boxes(lbl_dir / f"{img_path.stem}.txt", orig_shape)
        all_gts[idx] = gt_boxes
        total_gt += len(gt_boxes)

    map50, precision, recall = compute_ap50(all_preds, all_gts, total_gt)
    ort_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / ort_ms if ort_ms > 0 else 0.0

    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(map50, 4),
        "fps": round(fps, 2),
        "gecikme_ort_ms": round(ort_ms, 2),
        "gecikme_p95_ms": round(p95_ms, 2),
        "ornek_sayisi": len(latencies_ms),
        "ek_metrikler": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.sonuc)), exist_ok=True)
    with open(args.sonuc, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=2)

    print("Değerlendirme tamamlandı:", sonuc)


if __name__ == "__main__":
    main()
