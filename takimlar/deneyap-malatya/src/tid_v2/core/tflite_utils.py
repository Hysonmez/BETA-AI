"""TİD v2 ortak TFLite çalışma zamanı, kuantizasyon ve etiket yardımcıları."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from tid_v2.core.schema import FEATURE_DIM, TARGET_SEQ_LEN, get_display_name


def _import_tflite_module() -> tuple[Any, str]:
    """Önce hafif tflite_runtime, yoksa tensorflow.lite modülünü yükler."""
    try:
        import tflite_runtime.interpreter as tflite  # type: ignore

        return tflite, "tflite_runtime"
    except ImportError:
        import tensorflow as tf

        return tf.lite, "tensorflow.lite"


def load_tflite_interpreter(
    model_path: Path | str,
    num_threads: int = 4,
    delegate_path: str | None = None,
    artifacts_dir: Path | str | None = None,
) -> tuple[Any, str]:
    """TFLite yorumlayıcısını yükler; TIDL delegesi verilirse dener, olmazsa CPU'ya düşer."""
    tflite, runtime_name = _import_tflite_module()
    mpath = Path(model_path)

    if delegate_path:
        delegate_options: dict[str, str] = {}
        art_path = Path(artifacts_dir) if artifacts_dir else None
        if art_path is not None and art_path.is_dir() and any(art_path.iterdir()):
            delegate_options["artifacts_folder"] = str(art_path)

        candidates = [delegate_path]
        if Path(delegate_path).name != delegate_path:
            candidates.append(Path(delegate_path).name)

        for candidate in candidates:
            if "tidl" in candidate.lower() and "artifacts_folder" not in delegate_options:
                break
            try:
                load_delegate = getattr(tflite, "load_delegate", None)
                if load_delegate is None:
                    raise RuntimeError(f"{runtime_name} load_delegate desteklemiyor.")
                delegate = (
                    load_delegate(candidate, options=delegate_options)
                    if delegate_options
                    else load_delegate(candidate)
                )
                interpreter = tflite.Interpreter(
                    model_path=str(mpath),
                    experimental_delegates=[delegate],
                )
                interpreter.allocate_tensors()
                return interpreter, "NPU (TIDL)"
            except Exception:
                continue

    interpreter = tflite.Interpreter(model_path=str(mpath), num_threads=int(num_threads))
    interpreter.allocate_tensors()
    return interpreter, "CPU"


def prepare_tflite_input(
    seq_txf: np.ndarray,
    input_details: dict[str, Any],
    seq_len: int = TARGET_SEQ_LEN,
    feature_dim: int = FEATURE_DIM,
) -> np.ndarray:
    """(T, F) float32 diziyi (1, T, 1, F) TFLite girdi tensörüne (INT8/float32) hazırlar."""
    arr = np.asarray(seq_txf, dtype=np.float32)
    if arr.shape != (seq_len, feature_dim):
        raise ValueError(
            f"Beklenen dizi şekli ({seq_len}, {feature_dim}), gelen: {arr.shape}"
        )

    tensor = arr.reshape(1, seq_len, 1, feature_dim)
    dtype = np.dtype(input_details["dtype"])

    if dtype in (np.int8, np.uint8):
        scale, zero_point = input_details.get("quantization", (0.0, 0))
        if scale and scale > 0.0:
            q = np.round(tensor / np.float32(scale) + np.float32(zero_point))
            info = np.iinfo(dtype)
            q = np.clip(q, info.min, info.max)
            return q.astype(dtype)
    return tensor.astype(dtype)


def parse_tflite_output(
    raw_output: np.ndarray, output_details: dict[str, Any]
) -> np.ndarray:
    """TFLite çıktısını (INT8/uint8 ise dequantize ederek) 1D float32 olasılıklara çevirir."""
    arr = np.squeeze(np.asarray(raw_output))
    dtype = np.dtype(output_details["dtype"])

    if dtype in (np.int8, np.uint8):
        scale, zero_point = output_details.get("quantization", (0.0, 0))
        if scale and scale > 0.0:
            return (
                (arr.astype(np.float32) - np.float32(zero_point)) * np.float32(scale)
            ).astype(np.float32)
    return arr.astype(np.float32)


def load_model_labels(
    labels_path: Path | str,
) -> tuple[list[str], dict[str, str], dict[str, Any]]:
    """labels.json dosyasından (classes, display_names, payload) döndürür."""
    path = Path(labels_path)
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    classes = list(payload["classes"])
    raw_display = payload.get("display_names", {})
    display_names = {
        cls_name: raw_display.get(cls_name, get_display_name(cls_name))
        for cls_name in classes
    }
    return classes, display_names, payload
