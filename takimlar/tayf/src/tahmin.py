#!/usr/bin/env python3
"""TAYF — T3 Gemstone O1 kartı için tek dosyalık ONNX çıkarım betiği (v2).

Yalnızca numpy + onnxruntime (+ aynı klasördeki onisleme.py, model_v2b.onnx, siniflar.json) kullanır.
Güven eşiği (--esik, varsayılan 0.5): en yüksek olasılık eşiğin altındaysa "belirsiz" döndürür.
Etik: Demodülasyon yok; hiçbir paket alanı çözülmez.

Kullanım:
    python3 tahmin.py pencere.npy
    python3 tahmin.py /yol/pencereler_klasoru/ --esik 0.5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import onisleme


def softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return (e / np.sum(e)).astype(np.float32)


def load_classes(json_path: str) -> List[str]:
    with open(json_path, "r", encoding="utf-8") as fh:
        raw: Dict[str, str] = json.load(fh)
    return [raw[str(i)] for i in range(len(raw))]


def _default_model_path() -> str:
    for cand in (
        os.path.join(SCRIPT_DIR, "model_v2b.onnx"),
        os.path.join(os.path.dirname(SCRIPT_DIR), "model", "model_v2b.onnx"),
        os.path.join(SCRIPT_DIR, "model.onnx"),
    ):
        if os.path.isfile(cand):
            return cand
    return os.path.join(os.path.dirname(SCRIPT_DIR), "model", "model_v2b.onnx")


def predict_iq(
    iq: np.ndarray,
    session: ort.InferenceSession,
    input_name: str,
    classes: List[str],
    threshold: float = 0.5,
) -> Tuple[str, float, List[Tuple[str, float]]]:
    """complex64[25000] IQ penceresinden (karar, guven, ilk_3) döndürür; guven < threshold ise 'belirsiz'."""
    arr = np.asarray(iq, dtype=np.complex64).ravel()
    if len(arr) > onisleme.WINDOW_SAMPLES:
        arr = arr[: onisleme.WINDOW_SAMPLES]
    spec = onisleme.spektrogram(arr)
    inp = spec[None, None, :, :].astype(np.float32, copy=False)
    logits = session.run(None, {input_name: inp})[0][0]
    probs = softmax(logits)
    order = np.argsort(probs)[::-1]
    top3 = [(classes[int(i)], float(probs[int(i)])) for i in order[:3]]
    top_cls, top_prob = top3[0]
    decision = "belirsiz" if top_prob < threshold else top_cls
    return decision, top_prob, top3


def collect_npy_files(target: str) -> List[str]:
    if os.path.isfile(target):
        return [target]
    if os.path.isdir(target):
        return [
            os.path.join(target, fn)
            for fn in sorted(os.listdir(target))
            if fn.endswith(".npy")
        ]
    raise FileNotFoundError(f"Girdi bulunamadı: {target}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="TAYF tek dosyalık ONNX sinyal türü çıkarımı (v2)")
    parser.add_argument("girdi", help=".npy IQ penceresi (complex64, 25000) ya da .npy dosyaları içeren klasör")
    parser.add_argument("--model", default=_default_model_path(), help="ONNX model yolu (varsayılan: model_v2b.onnx)")
    parser.add_argument("--siniflar", default=os.path.join(SCRIPT_DIR, "siniflar.json"), help="siniflar.json yolu")
    parser.add_argument(
        "--esik",
        type=float,
        default=0.5,
        help="Belirsiz güven eşiği: max olasılık < esik ise 'belirsiz' (varsayılan: 0.5)",
    )
    args = parser.parse_args(argv)

    classes = load_classes(args.siniflar)
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    files = collect_npy_files(args.girdi)
    if not files:
        print(f"Hiç .npy dosyası bulunamadı: {args.girdi}", file=sys.stderr)
        return 1

    for path in files:
        t0 = time.perf_counter()
        iq = np.load(path)
        decision, conf, top3 = predict_iq(iq, sess, input_name, classes, threshold=args.esik)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        top3_str = ", ".join(f"{c}: {p * 100:.1f}%" for c, p in top3)
        print(f"{os.path.basename(path)} -> {decision} (güven: {conf * 100:.1f}%) | ilk 3: [{top3_str}] ({dt_ms:.2f} ms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
