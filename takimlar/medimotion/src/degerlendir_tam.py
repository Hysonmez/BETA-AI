"""Tam kare YOLOX çıkarımı ile COCO yol fotoğraflarını değerlendir."""
import argparse
import contextlib
import io
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO

from degerlendir import CLASSES, MODEL, TidlDetector, average_precision
from yolox_algilayici import on_isleme
from tam_kare import infer_full_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-seti", required=True, type=Path)
    parser.add_argument("--sonuc", required=True, type=Path)
    parser.add_argument("--cpu", action="store_true", help="Yerel ONNX Runtime kontrolü")
    args = parser.parse_args()

    gt = COCO(str(args.test_seti / "annotations.json"))
    ids = {c["name"]: c["id"] for c in gt.cats.values()}
    if not gt.imgs or any(name not in ids or not gt.getAnnIds(catIds=[ids[name]])
                          for name in CLASSES):
        parser.error("Test setinde çukur ve kasis etiketleri gerekli.")
    class_ids = [ids[name] for name in CLASSES]

    if args.cpu:
        model = ort.InferenceSession(
            str(MODEL / "medimotion_yolox_nano_lite.onnx"),
            providers=["CPUExecutionProvider"],
        )
        model.disable_fallback()
        input_name = model.get_inputs()[0].name
    else:
        model = TidlDetector()
        input_name = model.input_name

    predictions, times = [], []
    for image_id, record in sorted(gt.imgs.items()):
        path = args.test_seti / "images" / record["file_name"]
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Görüntü okunamadı: {path}")
        if not times:
            tensor, _ = on_isleme(image, giris_tipi="tensor(float)")
            model.run(None, {input_name: tensor})
            if not args.cpu:
                model.calls = 0

        start = perf_counter()
        for x1, y1, x2, y2, score, label in infer_full_frame(model, image, input_name):
            if int(label) not in range(len(CLASSES)) or score < 0.05:
                continue
            predictions.append({
                "image_id": image_id, "category_id": class_ids[int(label)],
                "bbox": [float(v) for v in (x1, y1, x2 - x1, y2 - y1)],
                "score": float(score),
            })
        times.append((perf_counter() - start) * 1000)

    with contextlib.redirect_stdout(io.StringIO()):
        metrics = average_precision(gt, predictions, class_ids)
    mean = float(np.mean(times))
    result = {
        "metrik_adi": "mAP@0.5 (cukur, kasis)",
        "metrik_degeri": sum(metrics.values()) / len(metrics),
        "ornek_sayisi": len(times),
        "fps": 1000 / mean,
        "gecikme_ort_ms": mean,
        "gecikme_p95_ms": float(np.percentile(times, 95)),
        "ek_metrikler": {**metrics, "tidl_cagrilari": 0 if args.cpu else model.calls},
    }
    args.sonuc.parent.mkdir(parents=True, exist_ok=True)
    args.sonuc.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
