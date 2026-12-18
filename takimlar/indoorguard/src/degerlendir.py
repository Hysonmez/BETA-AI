#!/usr/bin/env python3
"""IndoorGuard -- test-seti/ degerlendirme betigi.

Test setindeki her goruntude TIDL modelini calistirir, tahminleri YOLO
etiketleriyle karsilastirir ve mAP@0.5 (ek olarak mAP@0.5:0.95, gecikme ve
FPS) hesaplayip sonuc.json yazar.

Kullanim (takim dizininde):
    python3 src/degerlendir.py --test-seti test-seti --sonuc sonuc.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indoorguard.config import load_scene  # noqa: E402
from indoorguard.detector import OnnxDetector, box_iou  # noqa: E402

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


def read_classes(test_dir: Path) -> list[str]:
    path = test_dir / "siniflar.txt"
    if not path.is_file():
        raise SystemExit(f"HATA: siniflar.txt bulunamadi: {path}")
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names:
        raise SystemExit(f"HATA: siniflar.txt bos: {path}")
    return names


def read_ground_truth(test_dir: Path, images: list[Path], class_names: list[str], shapes: dict) -> list[dict]:
    labels_dir = test_dir / "etiketler"
    boxes = []
    for img_path in images:
        h, w = shapes[img_path.name]
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.is_file():
            raise SystemExit(f"HATA: etiket dosyasi yok: {label_path}")
        for line_no, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                raise SystemExit(f"HATA: {label_path}:{line_no} 5 alan bekleniyordu: {line!r}")
            cls_id = int(parts[0])
            if not 0 <= cls_id < len(class_names):
                raise SystemExit(f"HATA: {label_path}:{line_no} sinif no aralik disi: {cls_id}")
            cx, cy, bw, bh = (float(v) for v in parts[1:])
            x1 = (cx - bw / 2.0) * w
            y1 = (cy - bh / 2.0) * h
            x2 = (cx + bw / 2.0) * w
            y2 = (cy + bh / 2.0) * h
            box = np.clip(np.array([x1, y1, x2, y2], dtype=np.float32), 0.0, [w, h, w, h])
            boxes.append({"img": img_path.stem, "cls": cls_id, "box": box})
    return boxes


def average_precision(preds: list[dict], gts: list[dict], iou_threshold: float) -> float:
    """Tek sinif icin all-point interpolasyonlu AP (VOC2010+)."""
    if not gts:
        return float("nan")
    if not preds:
        return 0.0
    gt_by_img: dict[str, list[np.ndarray]] = {}
    for gt in gts:
        gt_by_img.setdefault(gt["img"], []).append(gt["box"])
    used = {img: np.zeros(len(boxes), dtype=bool) for img, boxes in gt_by_img.items()}

    order = sorted(range(len(preds)), key=lambda i: float(preds[i]["score"]), reverse=True)
    tp = np.zeros(len(order), dtype=np.float64)
    fp = np.zeros(len(order), dtype=np.float64)
    for rank, i in enumerate(order):
        pred = preds[i]
        img_boxes = gt_by_img.get(pred["img"], [])
        used_img = used.get(pred["img"])
        best_iou, best_j = 0.0, -1
        if used_img is not None:
            for j, gt_box in enumerate(img_boxes):
                if used_img[j]:
                    continue
                iou = box_iou(pred["box"], gt_box)
                if iou > best_iou:
                    best_iou, best_j = iou, j
        if best_j >= 0 and best_iou >= iou_threshold:
            used_img[best_j] = True
            tp[rank] = 1.0
        else:
            fp[rank] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(len(gts))
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate(config: str, test_dir: Path, sonuc_path: Path, detay_path: Path | None) -> dict:
    scene = load_scene(config)
    m = scene.model
    class_names = list(scene.class_names)

    test_classes = read_classes(test_dir)
    if test_classes != class_names:
        raise SystemExit(
            "HATA: test-seti/siniflar.txt modelin sinif sirasiyla ayni degil.\n"
            f"  test-seti: {test_classes}\n  model    : {class_names}"
        )

    images_dir = test_dir / "goruntuler"
    if not images_dir.is_dir():
        raise SystemExit(f"HATA: goruntuler klasoru yok: {images_dir}")
    images = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise SystemExit(f"HATA: goruntuler klasoru bos: {images_dir}")

    loaded = []
    shapes = {}
    for path in images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise SystemExit(f"HATA: goruntu okunamadi: {path}")
        loaded.append((path, image))
        shapes[path.name] = image.shape[:2]
    gts = read_ground_truth(test_dir, images, class_names, shapes)

    detector = OnnxDetector(
        m.path, scene.class_names, imgsz=m.imgsz, conf=m.conf, iou=m.iou,
        providers=m.providers, postproc=m.postproc, artifacts=m.artifacts,
        debug_level=m.debug_level,
    )
    print(f"model    : {m.path}  providers={detector.providers}  imgsz={m.imgsz}  conf={m.conf}")

    # Isitma: ilk TIDL cagrisinin ek yukunu gecikme olcumune katma.
    detector.detect(loaded[0][1])

    preds: list[dict] = []
    ms_list: list[float] = []
    per_image = []
    for path, image in loaded:
        t0 = time.perf_counter()
        detections = detector.detect(image)
        ms = (time.perf_counter() - t0) * 1000.0
        ms_list.append(ms)
        per_image.append({"goruntu": path.name, "gecikme_ms": round(ms, 2),
                          "tespit_sayisi": len(detections)})
        for det in detections:
            preds.append({
                "img": path.stem,
                "cls": int(det.cls_id),
                "score": float(det.score),
                "box": np.asarray(det.box, dtype=np.float32),
            })

    iou_thresholds = [round(0.5 + 0.05 * i, 2) for i in range(10)]  # 0.50 .. 0.95
    ap50 = []
    ap5095 = []
    ap50_per_class: dict[str, float] = {}
    for cls_id, cls_name in enumerate(class_names):
        cls_gts = [g for g in gts if g["cls"] == cls_id]
        if not cls_gts:
            continue
        cls_preds = [p for p in preds if p["cls"] == cls_id]
        ap_values = [average_precision(cls_preds, cls_gts, thr) for thr in iou_thresholds]
        ap50_val = ap_values[0]
        ap50.append(ap50_val)
        ap5095.append(float(np.mean(ap_values)))
        ap50_per_class[cls_name] = round(ap50_val, 4)

    if not ap50:
        raise SystemExit("HATA: test-seti/etiketler icinde hic nesne etiketi yok; mAP hesaplanamadi.")
    map50 = float(np.mean(ap50))
    map5095 = float(np.mean(ap5095))

    times = np.asarray(ms_list, dtype=np.float64)
    mean_ms = float(times.mean())
    p95_ms = float(np.percentile(times, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(map50, 4),
        "fps": round(fps, 2),
        "gecikme_ort_ms": round(mean_ms, 2),
        "gecikme_p95_ms": round(p95_ms, 2),
        "ornek_sayisi": len(images),
        "ek_metrikler": {
            "mAP@0.5:0.95": round(map5095, 4),
            **{f"AP50_{name}": value for name, value in sorted(ap50_per_class.items())},
        },
    }

    sonuc_path.parent.mkdir(parents=True, exist_ok=True)
    sonuc_path.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if detay_path is not None:
        detay_path.parent.mkdir(parents=True, exist_ok=True)
        detay = {
            "sonuc": sonuc,
            "sinif_AP50": ap50_per_class,
            "etiket_sayisi": len(gts),
            "tahmin_sayisi": len(preds),
            "goruntuler": per_image,
        }
        detay_path.write_text(json.dumps(detay, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"goruntu  : {len(images)}  etiket={len(gts)}  tahmin={len(preds)}")
    print(f"mAP@0.5  : {map50:.4f}   mAP@0.5:0.95: {map5095:.4f}")
    print("sinif AP50: " + ", ".join(f"{k}={v:.4f}" for k, v in sorted(ap50_per_class.items())))
    print(f"gecikme  : ort {mean_ms:.1f} ms  p95 {p95_ms:.1f} ms  -> {fps:.1f} FPS")
    print(f"yazildi  : {sonuc_path}")
    return sonuc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-seti", default=str(ROOT / "test-seti"))
    parser.add_argument("--sonuc", default=str(ROOT / "sonuc.json"))
    parser.add_argument("--detay", default=None, help="ek ayrintili JSON (varsayilan: sonuc.json yaninda detaylar.json)")
    parser.add_argument("--config", default=str(ROOT / "configs" / "eval.tidl.yaml"))
    args = parser.parse_args()

    sonuc_path = Path(args.sonuc)
    detay_path = Path(args.detay) if args.detay else sonuc_path.with_name("detaylar.json")
    evaluate(args.config, Path(args.test_seti), sonuc_path, detay_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
