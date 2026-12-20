"""FP32 PyTorch ve ONNX Runtime karşılaştırması. Yalnızca doğrulama oturumları."""

import argparse
from datetime import datetime
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.application.preprocessing import Preprocessor
from src.infrastructure.inference.contract import INPUT_NAME, INPUT_SIZE, MODEL, OUTPUT_NAME
from src.infrastructure.inference.onnx_engine import OnnxEngine, cpu_session
from .benchmark import benchmark_calls
from .evaluate_mlp import CHECKPOINT, cpu_run, load_checkpoint, logits_digest
from .export_onnx import verify_model
from .integrity import verified_development_windows
from .metrics import classification_metrics
from .preprocessing import CONFIG
from .sessions import SPLITS
from .storage import ROOT


REPORT = Path("docs/onnx_benchmark.json")
ATOL = 1e-5
RTOL = 1e-5


def compare_logits(reference: np.ndarray, observed: np.ndarray) -> dict:
    """İşaretli FP32 skorları için |fark| ≤ atol + rtol × |referans|."""
    if reference.shape != observed.shape or reference.ndim != 2 or not reference.size:
        raise ValueError("Skorların boyutları uyuşmuyor veya boş.")
    if not np.isfinite(reference).all() or not np.isfinite(observed).all():
        raise ValueError("Karşılaştırmada sonlu olmayan skor var.")
    diff = np.abs(reference.astype(np.float64) - observed.astype(np.float64))
    mismatches = np.flatnonzero(reference.argmax(axis=1) != observed.argmax(axis=1))
    outside = np.flatnonzero(~np.isclose(observed, reference, rtol=RTOL, atol=ATOL).all(axis=1))
    if mismatches.size or outside.size:
        row = int(mismatches[0]) if mismatches.size else int(outside[0])
        raise ValueError(
            f"Skor veya sınıf uyuşmazlığı, doğrulama sırası {row}. "
            f"PyTorch {reference[row]}, ONNX {observed[row]}, en büyük fark {diff.max()}"
        )
    return {
        "atol": ATOL, "rtol": RTOL, "logits_compared": int(diff.size),
        "max_absolute_error": float(diff.max()), "mean_absolute_error": float(diff.mean()),
        "prediction_agreement": float((len(reference) - mismatches.size) / len(reference)),
        "disagreements": int(mismatches.size), "within_tolerance": not outside.size,
    }


@cpu_run()
@torch.inference_mode()
def validate(root: Path = ROOT) -> dict:
    metadata = verify_model(root)
    processor = Preprocessor.load(root / CONFIG)
    model, checkpoint = load_checkpoint(root, processor)
    engine = OnnxEngine(root)
    pairs = list(verified_development_windows(root, processor.training_seed, "validation"))
    windows, targets = zip(*pairs)
    arrays = [engine.prepare(window) for window in windows]
    tensors = [torch.from_numpy(x) for x in arrays]

    # Aşama 7'deki aynı parti boyutu ve sırayla kayıtlı skorları tekrar doğrula.
    batch_size = checkpoint["training_config"]["batch_size"]
    batched = torch.cat([model(x) for x in torch.cat(tensors).split(batch_size)])
    if logits_digest(batched) != checkpoint["validation_logits_sha256"]:
        raise ValueError("Doğrulama skorları Aşama 7 kaydıyla eşleşmiyor.")

    # Her iki motor da aynı pencereyi aynı FP32 değerlerle tek başına çalıştırır.
    pt = np.concatenate([model(x).numpy() for x in tensors])
    runtime = np.concatenate([engine.predict_logits(x) for x in arrays])
    parity = compare_logits(pt, runtime)
    pt_ids, ort_ids = pt.argmax(axis=1), runtime.argmax(axis=1)
    if not np.array_equal(pt_ids, batched.argmax(dim=1).numpy()):
        raise ValueError("Tek pencere ve toplu PyTorch tahminleri uyuşmuyor.")

    # Model çağrısı öncesi tensörler ve besleme sözlükleri hazır.
    session = cpu_session((root / MODEL).read_bytes())
    pt_raw, pt_time = benchmark_calls(model.layers, tensors)
    ort_raw, ort_time = benchmark_calls(
        partial(session.run, [OUTPUT_NAME]), [{INPUT_NAME: x} for x in arrays]
    )
    if not np.array_equal(torch.cat(pt_raw).numpy(), pt) or not np.array_equal(
        np.concatenate([row[0] for row in ort_raw]), runtime
    ):
        raise ValueError("Saf çıkarım zamanlamasında farklı skorlar elde edildi.")

    def pytorch_pipeline(records):
        matrix = processor.prepare(records)
        x = np.asarray(matrix, dtype=np.float32).reshape(INPUT_SIZE, order="C")
        return int(model(torch.from_numpy(x)).argmax(dim=1).item())

    def onnx_pipeline(records):
        return int(engine.predict_logits(engine.prepare(records)).argmax(axis=1)[0])

    pt_full, pt_e2e = benchmark_calls(pytorch_pipeline, windows)
    ort_full, ort_e2e = benchmark_calls(onnx_pipeline, windows)
    if not np.array_equal(pt_ids, pt_full) or not np.array_equal(ort_ids, ort_full):
        raise ValueError("Uçtan uca tahminler saf model tahminleriyle eşleşmiyor.")

    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_origin": "synthetic", "split": "validation",
        "sessions": SPLITS["validation"], "windows": len(windows),
        "test_evaluated": False, "physical_validation": False, "tidl_evaluated": False,
        "model_sha256": metadata["sha256"], "model_size_bytes": metadata["model_size_bytes"],
        "checkpoint_sha256": sha256((root / CHECKPOINT).read_bytes()).hexdigest(),
        "checkpoint_epoch": checkpoint["epoch"],
        "preprocessing_version": metadata["preprocessing_version"],
        "class_order": list(engine.class_labels), "parity": parity,
        "environment": {
            "device": "PC CPU", "platform": platform.platform(), "processor": platform.processor(),
            "python": platform.python_version(), "torch": str(torch.__version__),
            "numpy": np.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
            "execution_providers": list(engine.providers), "threads": 1,
        },
        "pytorch": {
            "metrics": classification_metrics(targets, pt_ids),
            "model_only": pt_time, "end_to_end": pt_e2e,
        },
        "onnxruntime": {
            "metrics": classification_metrics(targets, ort_ids),
            "model_only": ort_time, "end_to_end": ort_e2e,
        },
    }


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = validate()
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    (ROOT / REPORT).write_text(text + "\n", encoding="utf-8", newline="\n")
    print("PC CPU, sentetik doğrulama", report["windows"], "pencere")
    print(report["parity"])
    for name in ("pytorch", "onnxruntime"):
        data = report[name]
        print(name, "makro F1", data["metrics"]["macro_f1"],
              "medyan µs", data["model_only"]["median_us"], data["end_to_end"]["median_us"])


if __name__ == "__main__":
    main()
