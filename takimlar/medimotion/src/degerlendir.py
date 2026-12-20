"""Etiketli COCO yol fotoğraflarını Gemstone O1 üzerinde değerlendir."""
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
from pycocotools.cocoeval import COCOeval

from parcali_test import detect

MODEL = Path(__file__).resolve().parents[1] / "model" / "yolox"
CLASSES = ("cukur", "kasis")


class TidlDetector:
    def __init__(self):
        self.session = ort.InferenceSession(
            str(MODEL / "medimotion_yolox_nano_lite.onnx"),
            providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
            provider_options=[{"artifacts_folder": str(MODEL / "artifacts")}, {}],
        )
        self.session.disable_fallback()
        if "TIDLExecutionProvider" not in self.session.get_providers():
            raise RuntimeError("TIDL etkinleşmedi.")
        self.input_name = self.session.get_inputs()[0].name
        self.calls = 0

    def run(self, _, feed):
        result = self.session.run(None, {self.input_name: feed["images"]})[0]
        stats = self.session.get_TI_benchmark_data()
        if not any(stats.get(key[:-5] + "end", 0) > value for key, value in stats.items()
                   if key.startswith("ts:subgraph_") and key.endswith("_proc_start")):
            raise RuntimeError("Kart bu çıkarım için TIDL çalışma süresi bildirmedi.")
        self.calls += 1
        return [np.asarray(result).reshape(-1, 6)]


def average_precision(gt, predictions, class_ids):
    gt.dataset.setdefault("info", {})
    if predictions:
        detected = gt.loadRes(predictions)
    else:
        detected = COCO()
        detected.dataset = {**gt.dataset, "annotations": []}
        detected.createIndex()
    evaluator = COCOeval(gt, detected, "bbox")
    evaluator.params.catIds = class_ids
    evaluator.params.iouThrs = np.array([0.50])
    evaluator.evaluate()
    evaluator.accumulate()
    scores = {}
    for name, category in zip(CLASSES, class_ids):
        index = evaluator.params.catIds.index(category)
        values = evaluator.eval["precision"][0, :, index, 0, -1]
        valid = values[values >= 0]
        if not valid.size:
            raise ValueError(f"Test setinde değerlendirilebilir {name} etiketi bulunamadı.")
        scores[f"AP50_{name}"] = float(valid.mean())
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-seti", required=True, type=Path)
    parser.add_argument("--sonuc", required=True, type=Path)
    args = parser.parse_args()
    labels = args.test_seti / "annotations.json"
    if not labels.is_file():
        parser.error(f"Bağımsız COCO test etiketleri eksik: {labels}")
    gt = COCO(str(labels))
    ids = {c["name"]: c["id"] for c in gt.cats.values()}
    if any(name not in ids for name in CLASSES):
        parser.error("COCO kategorilerinde cukur ve kasis gerekli.")
    class_ids = [ids[name] for name in CLASSES]
    if not gt.imgs or any(not gt.getAnnIds(catIds=[category]) for category in class_ids):
        parser.error("Test setinde iki sınıfın da etiketli örneği gerekli.")

    model = TidlDetector()
    predictions, times = [], []
    for image_id, record in sorted(gt.imgs.items()):
        image = cv2.imread(str(args.test_seti / "images" / record["file_name"]))
        if image is None:
            raise ValueError(f"Görüntü okunamadı: {record['file_name']}")
        if not times:
            detect(model, image)
            model.calls = 0
        start = perf_counter()
        boxes, _ = detect(model, image)
        times.append((perf_counter() - start) * 1000)
        for x1, y1, x2, y2, score, label in boxes:
            predictions.append({"image_id": image_id, "category_id": class_ids[label],
                                "bbox": [x1, y1, x2-x1, y2-y1], "score": score})
    with contextlib.redirect_stdout(io.StringIO()):
        metrics = average_precision(gt, predictions, class_ids)
    mean = float(np.mean(times))
    result = {"metrik_adi": "mAP@0.5 (cukur, kasis)",
              "metrik_degeri": sum(metrics.values()) / len(metrics),
              "ornek_sayisi": len(times), "fps": 1000 / mean, "gecikme_ort_ms": mean,
              "gecikme_p95_ms": float(np.percentile(times, 95)),
              "ek_metrikler": {**metrics, "tidl_cagrilari": model.calls}}
    args.sonuc.parent.mkdir(parents=True, exist_ok=True)
    args.sonuc.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
