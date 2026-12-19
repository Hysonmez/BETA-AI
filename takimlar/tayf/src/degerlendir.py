#!/usr/bin/env python3
"""TAYF — test-seti/ değerlendirme betiği (yalnızca numpy + onnxruntime CPU).

İnternet kullanmaz; test-seti/etiketler.csv içindeki int16 IQ pencerelerini
model/model_v2b.onnx üzerinden geçirir ve olcum/calistir.py biçiminde sonuc.json yazar.
Etik: Demodülasyon yok; hiçbir paket alanı çözülmez.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import onnxruntime as ort

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TAKIM_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import onisleme  # noqa: E402


def load_classes(json_path: str) -> List[str]:
    with open(json_path, "r", encoding="utf-8") as fh:
        raw: Dict[str, str] = json.load(fh)
    return [raw[str(i)] for i in range(len(raw))]


def load_iq_window(path: str) -> np.ndarray:
    """int16 (25000, 2) [I, Q] veya complex64 .npy dosyasını complex64[25000] olarak yükler."""
    arr = np.load(path)
    if arr.dtype == np.int16:
        if arr.ndim == 2 and arr.shape[1] == 2:
            re = arr[:, 0].astype(np.float32)
            im = arr[:, 1].astype(np.float32)
        else:
            flat = arr.ravel()
            re = flat[0::2].astype(np.float32)
            im = flat[1::2].astype(np.float32)
        iq = (re + 1j * im) / np.float32(32767.0)
        return iq.astype(np.complex64, copy=False)
    return np.asarray(arr, dtype=np.complex64).ravel()


def softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return (e / np.sum(e)).astype(np.float32)


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> tuple[float, List[float]]:
    f1_per_class: List[float] = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1_per_class.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1_per_class)), f1_per_class


def main() -> int:
    parser = argparse.ArgumentParser(description="TAYF ONNX CPU değerlendirme betiği")
    parser.add_argument(
        "--test-seti",
        default=os.path.join(TAKIM_DIR, "test-seti"),
        help="test-seti/ klasörü yolu",
    )
    parser.add_argument(
        "--model",
        default=os.path.join(TAKIM_DIR, "model", "model_v2b.onnx"),
        help="ONNX model dosyası yolu",
    )
    parser.add_argument(
        "--siniflar",
        default=os.path.join(SCRIPT_DIR, "siniflar.json"),
        help="siniflar.json yolu",
    )
    parser.add_argument(
        "--sonuc",
        default=os.path.join(TAKIM_DIR, "sonuc.json"),
        help="Çıktı sonuc.json yolu",
    )
    parser.add_argument(
        "--esik",
        type=float,
        default=0.5,
        help="Ek güven eşiği raporu için eşik değeri (varsayılan: 0.5)",
    )
    args = parser.parse_args()

    classes = load_classes(args.siniflar)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    num_classes = len(classes)

    csv_path = os.path.join(args.test_seti, "etiketler.csv")
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print(f"HATA: {csv_path} boş", file=sys.stderr)
        return 1

    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    # Disk G/Ç'yi çıkarım gecikmesinden ayırmak için örnekleri önceden yükle
    samples = []
    y_true_list = []
    for row in rows:
        iq_path = os.path.join(args.test_seti, row["dosya"])
        samples.append(load_iq_window(iq_path))
        y_true_list.append(class_to_idx[row["sinif"]])

    # Isınma çalışması (ölçüme dahil değil)
    warm_spec = onisleme.spektrogram(samples[0])[None, None, :, :]
    session.run(None, {input_name: warm_spec})

    y_pred_list: List[int] = []
    max_probs: List[float] = []
    latencies_ms: List[float] = []

    for iq in samples:
        t0 = time.perf_counter()
        spec = onisleme.spektrogram(iq)
        inp = spec[None, None, :, :].astype(np.float32, copy=False)
        logits = session.run(None, {input_name: inp})[0][0]
        probs = softmax(logits)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        pred_idx = int(np.argmax(probs))
        y_pred_list.append(pred_idx)
        max_probs.append(float(probs[pred_idx]))
        latencies_ms.append(dt_ms)

    y_true = np.asarray(y_true_list, dtype=np.int64)
    y_pred = np.asarray(y_pred_list, dtype=np.int64)
    max_p = np.asarray(max_probs, dtype=np.float32)
    lat = np.asarray(latencies_ms, dtype=np.float64)

    macro_f1, f1_per_class = compute_macro_f1(y_true, y_pred, num_classes)
    acc = float(np.mean(y_true == y_pred))

    cov_mask = max_p >= args.esik
    coverage = float(np.mean(cov_mask))
    if np.any(cov_mask):
        cov_classes = sorted(set(y_true[cov_mask].tolist()) | set(y_pred[cov_mask].tolist()))
        cov_f1s = []
        for c in cov_classes:
            tp = int(np.sum((y_true[cov_mask] == c) & (y_pred[cov_mask] == c)))
            fp = int(np.sum((y_true[cov_mask] != c) & (y_pred[cov_mask] == c)))
            fn = int(np.sum((y_true[cov_mask] == c) & (y_pred[cov_mask] != c)))
            denom = 2 * tp + fp + fn
            cov_f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
        cov_macro_f1 = float(np.mean(cov_f1s))
    else:
        cov_macro_f1 = 0.0

    ort_ms = float(np.mean(lat))
    p95_ms = float(np.percentile(lat, 95))
    fps = 1000.0 / ort_ms if ort_ms > 0.0 else 0.0

    ek_metrikler: Dict[str, float] = {
        "dogruluk": round(acc, 4),
        "guven_05_kapsama": round(coverage, 4),
        "guven_05_macro_f1": round(cov_macro_f1, 4),
    }
    for cls_name, f1_val in zip(classes, f1_per_class):
        ek_metrikler[f"f1_{cls_name}"] = round(f1_val, 4)

    sonuc = {
        "metrik_adi": "macro_f1",
        "metrik_degeri": round(macro_f1, 4),
        "fps": round(fps, 2),
        "gecikme_ort_ms": round(ort_ms, 3),
        "gecikme_p95_ms": round(p95_ms, 3),
        "ornek_sayisi": int(len(y_true)),
        "ek_metrikler": ek_metrikler,
    }

    out_dir = os.path.dirname(os.path.abspath(args.sonuc))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.sonuc, "w", encoding="utf-8") as fh:
        json.dump(sonuc, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    print(
        f"TAYF değerlendirme tamamlandı: ornek={len(y_true)} | "
        f"macro_f1={macro_f1:.4f} | dogruluk={acc:.4f} | "
        f"ort={ort_ms:.3f} ms | p95={p95_ms:.3f} ms | fps={fps:.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
