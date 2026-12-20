"""PC'de tek pencere tahminlerinin gecikmesini ölçer."""

from collections.abc import Callable, Sequence
from time import perf_counter_ns
from typing import Protocol, TypeVar

import numpy as np

Input = TypeVar("Input")
Output = TypeVar("Output")


class Predictor(Protocol):
    def predict(self, X: np.ndarray) -> np.ndarray: ...


def benchmark_calls(
    operation: Callable[[Input], Output], samples: Sequence[Input], *,
    warmup: int = 10, repeats: int = 3,
) -> tuple[list[Output], dict]:
    """Yalnızca verilen çağrıyı zamanlar. Tekrarları yeni örnek olarak saymaz."""
    if not len(samples) or warmup < 0 or repeats < 1:
        raise ValueError("Ölçüm için örnekler ve pozitif tekrar sayısı gerekli.")
    for i in range(warmup):
        operation(samples[i % len(samples)])

    durations = []
    predictions = []
    for run in range(repeats):
        for i, window in enumerate(samples):
            start = perf_counter_ns()
            result = operation(window)
            durations.append(perf_counter_ns() - start)
            if run == 0:
                predictions.append(result)
            elif not np.array_equal(result, predictions[i]):
                raise ValueError("Tekrarlanan tahminler uyuşmuyor.")

    microseconds = np.asarray(durations) / 1000.0
    return predictions, {
        "batch_size": 1,
        "warmup_calls": warmup,
        "repeats": repeats,
        "timed_calls": len(durations),
        "mean_us": float(microseconds.mean()),
        "median_us": float(np.median(microseconds)),
        "p95_us": float(np.percentile(microseconds, 95)),
    }


def benchmark_predict(
    predictor: Predictor, X: np.ndarray, *, warmup: int = 10, repeats: int = 3
) -> tuple[np.ndarray, dict]:
    """Sadece predict çağrısını, her defasında bir pencere için ölçer."""
    if X.ndim != 2:
        raise ValueError("İki boyutlu bir matris gerekli.")
    windows = [X[i : i + 1] for i in range(len(X))]
    results, times = benchmark_calls(predictor.predict, windows, warmup=warmup, repeats=repeats)
    if any(result.shape != (1,) for result in results):
        raise ValueError("Her pencere için bir sınıf tahmini gerekli.")
    return np.concatenate(results), times
