"""Offline image classification metrics for the official result schema."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from youthx.model import Detector, read_image

IMAGE_SUFFIXES = {".pgm", ".png", ".jpg", ".jpeg"}


def images(root):
    for label, name in enumerate(("temiz", "kusurlu")):
        directory = root / "goruntuler" / name
        paths = sorted(path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise ValueError(f"Sınıf boş: {directory}")
        for path in paths:
            yield path, label


def evaluate(root, detector, threshold):
    tp = fp = tn = fn = 0
    durations = []
    for path, label in images(root):
        image = read_image(path)
        start = time.perf_counter()
        score, _ = detector.detect(image)
        durations.append(time.perf_counter() - start)
        predicted = int(score >= threshold)
        tp += predicted == label == 1
        tn += predicted == label == 0
        fp += predicted == 1 and label == 0
        fn += predicted == 0 and label == 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    synthetic = (root / "sentetik-demo.json").is_file()
    return {
        "metrik_adi": "F1 (sentetik demo)" if synthetic else "F1",
        "metrik_degeri": 2 * tp / (2 * tp + fp + fn),
        "fps": len(durations) / sum(durations),
        "gecikme_ort_ms": float(np.mean(durations) * 1000),
        "gecikme_p95_ms": float(np.percentile(durations, 95) * 1000),
        "ornek_sayisi": len(durations),
        "saglayici": detector.provider,
        "ek_metrikler": {
            "precision": precision, "recall": recall, "tp": tp, "fp": fp,
            "tn": tn, "fn": fn,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-seti", type=Path, required=True)
    parser.add_argument("--sonuc", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", default="numpy", choices=("numpy", "onnx", "tidl"))
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--threshold", type=float, default=0.55)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("threshold 0 ile 1 arasında olmalı")
    result = evaluate(args.test_seti, Detector(args.model, args.backend, args.artifacts), args.threshold)
    args.sonuc.parent.mkdir(parents=True, exist_ok=True)
    temp = args.sonuc.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(args.sonuc)
    print(f"{result['metrik_adi']} = {result['metrik_degeri']:.4f} | {result['ornek_sayisi']} örnek")


if __name__ == "__main__":
    main()
