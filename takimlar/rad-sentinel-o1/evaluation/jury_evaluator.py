"""Her dosyayı tek başına değerlendirir. Eğitim veya akış durumu kullanmaz."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import perf_counter_ns
from typing import TypeVar

import numpy as np

from src.application.inference_orchestrator import WindowEngine
from src.application.metrics import classification_metrics
from src.application.window import EnvironmentalWindow
from src.domain import DataOrigin
from src.infrastructure.quality_dataset import read_index, read_window


Prepared = TypeVar("Prepared")


@dataclass(frozen=True, slots=True)
class SampleResult:
    filename: str
    reference: int
    prediction: int
    inference_ms: float
    end_to_end_ms: float


@dataclass(frozen=True, slots=True)
class Evaluation:
    predictions: list[SampleResult]
    metrics: dict
    performance: dict

    def official_result(self) -> dict:
        timing = self.performance["inference_ms"]
        return {
            "metrik_adi": "macro_f1",
            "metrik_degeri": self.metrics["macro_f1"],
            "fps": self.performance["windows_per_second"],
            "gecikme_ort_ms": timing["mean"],
            "gecikme_p95_ms": timing["p95"],
            "ornek_sayisi": self.metrics["evaluated_samples"],
            "ek_metrikler": {
                key: self.metrics[key] for key in ("accuracy", "macro_precision", "macro_recall")
            },
        }


class EvaluationError(RuntimeError):
    """Hatalı pencere atlanmaz. Eksik koşunun sayıları yalnız hata kaydına gider."""

    def __init__(self, name: str, total: int, evaluated: int, reason: Exception) -> None:
        self.counts = {
            "total_samples": total, "evaluated_samples": evaluated, "failed_samples": 1,
            "unprocessed_samples": total - evaluated - 1,
        }
        super().__init__(f"{name} değerlendirilemedi. {reason}")


def _latencies(values: list[float]) -> dict[str, float]:
    median, p95, p99 = np.percentile(values, (50, 95, 99))
    return {"mean": float(np.mean(values)), "median": float(median),
            "p95": float(p95), "p99": float(p99)}


def evaluate(
    directory: Path, engine: WindowEngine[Prepared], *,
    clock_ns: Callable[[], int] = perf_counter_ns,
) -> Evaluation:
    """Süreler ilk çağrıyı da içerir. Model ve oturum bu işlevden önce kurulur."""
    start = clock_ns()
    labels = engine.class_labels
    targets = read_index(directory, labels)
    results = []
    loop_start = clock_ns()
    for name in targets:
        try:
            sample_start = clock_ns()
            window = EnvironmentalWindow(
                observations=read_window(directory, name), data_origin=DataOrigin.SIMULATED,
            )
            features = engine.prepare(window.observations)
            inference_start = clock_ns()
            decision = engine.predict_prepared(window, features)
            inference_end = clock_ns()
            if decision.reading is not window or len(decision.logits) != len(labels):
                raise ValueError("Model yanıtı pencere veya sınıf sayısıyla uyuşmuyor.")
            if not all(map(isfinite, decision.logits)):
                raise ValueError("Model sonlu olmayan skor üretti.")
            index = max(range(len(labels)), key=decision.logits.__getitem__)
            if decision.value != index or decision.class_label != labels[index]:
                raise ValueError("Sınıf kararı metadata veya logitler ile uyuşmuyor.")
            results.append(SampleResult(
                filename=name, reference=targets[name], prediction=index,
                inference_ms=(inference_end - inference_start) / 1e6,
                end_to_end_ms=(clock_ns() - sample_start) / 1e6,
            ))
        except Exception as error:
            raise EvaluationError(name, len(targets), len(results), error) from error

    loop_seconds = (clock_ns() - loop_start) / 1e9
    if loop_seconds <= 0:
        raise RuntimeError("Pencere işleme süresi ölçülemedi.")
    metrics = classification_metrics(
        (r.reference for r in results), (r.prediction for r in results), labels=labels,
    )
    metrics.update(total_samples=len(targets), evaluated_samples=len(results),
                   failed_samples=len(targets) - len(results))
    performance = {
        "inference_ms": _latencies([r.inference_ms for r in results]),
        "end_to_end_ms": _latencies([r.end_to_end_ms for r in results]),
        "sample_loop_seconds": loop_seconds,
        "windows_per_second": len(results) / loop_seconds,
        "evaluation_seconds": (clock_ns() - start) / 1e9,
    }
    return Evaluation(results, metrics, performance)
