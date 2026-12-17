#!/usr/bin/env python3
"""DecoyGuard-Edge Otomatik Jüri Değerlendirme Betiği (Mod A — Offline).

`degerlendir.sh` tarafından internetsiz ortamda çağrılır:
  - `$TEST_SETI/siniflar.txt` ve `$TEST_SETI/goruntuler/<sinif_adi>/` yapısını okur.
  - MobileNetV3-Small ONNX sınıflandırıcıyı (TIDLExecutionProvider -> CPU fallback) çalıştırır.
  - `f1_macro`, `accuracy`, `decoy_recall`, `fps`, `gecikme_ort_ms`, `gecikme_p95_ms`,
    `ornek_sayisi` metriklerini `$CIKTI_DIZINI/sonuc.json` dosyasına yazar.

Kullanım:
    python3 src/evaluate.py --test-seti "$TEST_SETI" --sonuc "$CIKTI_DIZINI/sonuc.json"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from inference import DECOY_CLASSES, DecoyClassifierORT

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_test_samples(test_dir: Path, fallback_classes: list[str]) -> tuple[list[str], list[tuple[Path, str]]]:
    """`test-seti/goruntuler/<sinif>/` ve `test-seti/siniflar.txt` yapısını okur."""
    siniflar_path = test_dir / "siniflar.txt"
    if siniflar_path.is_file():
        classes = [
            line.strip()
            for line in siniflar_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    else:
        classes = list(fallback_classes)

    img_root = test_dir / "goruntuler"
    if not img_root.is_dir():
        raise FileNotFoundError(f"test-seti/goruntuler/ klasörü bulunamadı: {img_root}")

    samples: list[tuple[Path, str]] = []
    for cls_name in classes:
        cls_dir = img_root / cls_name
        if not cls_dir.is_dir():
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                samples.append((img_path, cls_name))

    if not samples:
        raise RuntimeError(f"Değerlendirilecek test görseli bulunamadı: {img_root}")
    return classes, samples


def compute_metrics_numpy(
    y_true: list[str],
    y_pred: list[str],
    classes: list[str],
) -> tuple[float, float, float]:
    """scikit-learn bağımlılığı olmadan f1_macro, accuracy ve decoy_recall hesaplar."""
    n = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / n if n > 0 else 0.0

    f1_list: list[float] = []
    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1_list.append((2.0 * tp) / denom)
        else:
            # Test setinde bu sınıftan örnek yoksa makro ortalamayı bozmamak için 0.0 ekleme
            if any(t == cls for t in y_true):
                f1_list.append(0.0)
    f1_macro = float(np.mean(f1_list)) if f1_list else 0.0

    # Decoy yakalama duyarlılığı (sahte maketlerin kaçı doğru biçimde DECOY olarak yakalandı?)
    decoy_tp = sum(1 for t, p in zip(y_true, y_pred) if t in DECOY_CLASSES and p in DECOY_CLASSES)
    decoy_total = sum(1 for t in y_true if t in DECOY_CLASSES)
    decoy_recall = (decoy_tp / decoy_total) if decoy_total > 0 else 0.0

    return f1_macro, accuracy, decoy_recall


def evaluate(
    model_path: Path,
    test_dir: Path,
    sonuc_path: Path,
    prefer_tidl: bool = True,
) -> dict:
    classifier = DecoyClassifierORT(model_path, prefer_tidl=prefer_tidl)
    classes, samples = load_test_samples(test_dir, classifier.classes)

    # Isınma (warmup) — ilk çıkarım derleme/önbellek sapmasını ölçüm dışında tutar
    first_img = cv2.imread(str(samples[0][0]))
    if first_img is not None:
        for _ in range(min(3, len(samples))):
            classifier.predict(first_img)

    y_true: list[str] = []
    y_pred: list[str] = []
    latencies_ms: list[float] = []
    predictions_log: list[dict] = []

    for img_path, true_cls in samples:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        out = classifier.predict(img)
        y_true.append(true_cls)
        y_pred.append(out.class_name)
        latencies_ms.append(out.latency_ms)
        predictions_log.append(
            {
                "dosya": str(img_path.relative_to(test_dir)),
                "gercek": true_cls,
                "tahmin": out.class_name,
                "karar": out.decision,
                "guven": round(out.confidence, 4),
                "gecikme_ms": round(out.latency_ms, 3),
            }
        )

    if not y_true:
        raise RuntimeError("Hiçbir test görseli okunamadı.")

    f1_macro, accuracy, decoy_recall = compute_metrics_numpy(y_true, y_pred, classes)
    lat_arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(lat_arr))
    p95_ms = float(np.percentile(lat_arr, 95))
    fps = float(1000.0 / mean_ms) if mean_ms > 0 else 0.0

    sonuc = {
        "metrik_adi": "f1_macro",
        "metrik_degeri": round(f1_macro, 4),
        "fps": round(fps, 2),
        "gecikme_ort_ms": round(mean_ms, 2),
        "gecikme_p95_ms": round(p95_ms, 2),
        "ornek_sayisi": len(y_true),
        "ek_metrikler": {
            "accuracy": round(accuracy, 4),
            "decoy_recall": round(decoy_recall, 4),
        },
    }

    sonuc_path.parent.mkdir(parents=True, exist_ok=True)
    sonuc_path.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Detaylı tahmin günlüğü (olcum/calistir.py CIKTI_DIZINI içindeki ek dosyaları da saklar)
    detay_path = sonuc_path.parent / "tahminler.json"
    detay_path.write_text(
        json.dumps(
            {
                "provider": classifier.active_provider,
                "model": str(model_path.name),
                "ozet": sonuc,
                "tahminler": predictions_log,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"[DecoyGuard-Edge] Provider: {classifier.active_provider} | "
        f"n={len(y_true)} | f1_macro={sonuc['metrik_degeri']:.4f} | "
        f"acc={accuracy:.4f} | decoy_recall={decoy_recall:.4f} | "
        f"FPS={sonuc['fps']:.2f} | ort={sonuc['gecikme_ort_ms']:.2f} ms"
    )
    return sonuc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DecoyGuard-Edge offline değerlendirme betiği.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("model/decoy_classifier.onnx"),
        help="Sınıflandırıcı ONNX model yolu",
    )
    parser.add_argument("--test-seti", type=Path, required=True, help="test-seti/ klasör yolu")
    parser.add_argument("--sonuc", type=Path, required=True, help="Yazılacak sonuc.json yolu")
    parser.add_argument("--cpu-only", action="store_true", help="TIDL yerine yalnızca CPU kullan")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    evaluate(
        model_path=args.model,
        test_dir=args.test_seti,
        sonuc_path=args.sonuc,
        prefer_tidl=not args.cpu_only,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
