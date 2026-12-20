"""Üç referans yöntemini yalnızca sentetik doğrulama kümesinde karşılaştırır."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import pickle
import platform
from time import perf_counter_ns
import warnings

import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from src.application.features import FEATURE_NAMES, INPUT_SHAPE
from src.application.preprocessing import DATASET_VERSION, PREPROCESSING_VERSION, Preprocessor
from training.benchmark import benchmark_predict
from training.integrity import verified_development_windows
from training.metrics import classification_metrics
from training.preprocessing import CONFIG, fit_training
from training.sessions import LABELS, SPLITS
from training.storage import ROOT
from .logistic_regression import build_logistic_regression
from .random_forest import build_random_forest
from .rule_based import RuleBasedBaseline


RESULTS = Path("docs/baseline_results.json")
ARTIFACTS = Path("data/baselines")


def load_inputs(
    root: Path, split: str, processor: Preprocessor
) -> tuple[np.ndarray, np.ndarray]:
    """Yalnızca sayısal pencereyi düzleştirir. Hedef ayrı bir vektördür."""
    matrices, targets = [], []
    for records, target in verified_development_windows(root, processor.training_seed, split):
        matrices.append(processor.prepare(records))
        targets.append(target)
    features = np.asarray(matrices, dtype=np.float64)
    if features.shape != (len(targets), *INPUT_SHAPE) or not np.isfinite(features).all():
        raise ValueError("Beklenen sonlu özellik matrisi elde edilemedi.")
    if set(targets) != set(range(len(LABELS))):
        raise ValueError(f"{split} tüm sınıfları içermeli.")
    return features.reshape(len(targets), prod(INPUT_SHAPE), order="C"), np.asarray(targets)


def run_comparison(root: Path = ROOT) -> tuple[dict, dict[str, bytes]]:
    """Diskteki katsayıları doğrular. İki fit çağrısına da yalnız eğitim dizileri gider."""
    processor = Preprocessor.load(root / CONFIG)
    if processor != fit_training(root):
        raise ValueError("Kayıtlı ön işleme katsayıları eğitim kümesiyle uyuşmuyor.")
    train_x, train_y = load_inputs(root, "train", processor)
    models = {
        "rule_based": RuleBasedBaseline(),
        "logistic_regression": build_logistic_regression(),
        "random_forest": build_random_forest(),
    }
    results = {}
    artifacts = {}
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for name, model in models.items():
            elapsed_ms = None
            size = None
            learned = name != "rule_based"
            if learned:
                start = perf_counter_ns()
                model.fit(train_x, train_y)
                elapsed_ms = (perf_counter_ns() - start) / 1_000_000
                artifacts[name] = pickle.dumps(model, protocol=5)
                size = len(artifacts[name])
            results[name] = {
                "learned": learned,
                "parameters": model.get_params() if learned else None,
                "training_time_ms": elapsed_ms,
                "model_size_bytes": size,
            }

        # Doğrulama örnekleri ancak iki eğitim de bittikten sonra açılır.
        val_x, val_y = load_inputs(root, "validation", processor)
        for name, model in models.items():
            predictions, latency = benchmark_predict(model, val_x)
            results[name]["inference"] = latency
            results[name]["metrics"] = classification_metrics(val_y, predictions)

    report = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "data_origin": "synthetic",
        "physical_validation": False,
        "dataset_version": DATASET_VERSION,
        "dataset_seed": processor.training_seed,
        "preprocessing_version": PREPROCESSING_VERSION,
        "preprocessing_sha256": sha256((root / CONFIG).read_bytes()).hexdigest(),
        "feature_names": list(FEATURE_NAMES),
        "input_shape": list(INPUT_SHAPE),
        "flatten_order": "C",
        "input_width": train_x.shape[1],
        "class_order": list(LABELS),
        "confusion_matrix_rows": "actual",
        "zero_division": 0,
        "training": {"split": "train", "windows": len(train_y), "sessions": SPLITS["train"]},
        "evaluation": {
            "split": "validation", "windows": len(val_y), "sessions": SPLITS["validation"]
        },
        "test_evaluated": False,
        "environment": {
            "device": "PC CPU",
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "thread_limit": 1,
        },
        "timing": {
            "clock": "perf_counter_ns",
            "training": "one fit call",
            "inference": "predict only, preprocessed input",
            "serialization": "pickle protocol 5, uncompressed",
        },
        "models": results,
    }
    return report, artifacts


def save_results(root: Path, report: dict, artifacts: dict[str, bytes]) -> None:
    """Yerel araştırma modellerini yarışmanın model dizininden ayrı saklar."""
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    (root / ARTIFACTS).mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        (root / ARTIFACTS / f"{name}.pkl").write_bytes(content)
    (root / RESULTS).write_text(payload, encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PC'de yalnızca train ve validation ile karşılaştır. Yerel modelleri ve raporu güncelle."
    )
    parser.parse_args()
    report, artifacts = run_comparison()
    save_results(ROOT, report, artifacts)
    print("Sentetik doğrulama kümesi, PC CPU")
    for name, result in report["models"].items():
        metrics = result["metrics"]
        print(name, "macro F1", metrics["macro_f1"], "accuracy", metrics["accuracy"])
    print("Ayrıntılar", RESULTS.as_posix())


if __name__ == "__main__":
    main()
