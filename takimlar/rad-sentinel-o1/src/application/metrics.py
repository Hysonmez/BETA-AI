"""Eğitim ve çevrimdışı değerlendirme için ortak sınıflandırma metrikleri."""

from collections.abc import Iterable
from math import fsum
from numbers import Integral


def _class_id(value: int, size: int) -> int:
    """NumPy tam sayıları da kabul edilir. Geçersiz sınıflar atlanmaz."""
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < size:
        raise ValueError(f"Geçersiz sınıf numarası: {value!r}")
    return int(value)


def classification_metrics(
    y_true: Iterable[int], y_pred: Iterable[int], *, labels: tuple[str, ...]
) -> dict:
    """Satırları gerçek, sütunları tahmin edilen sınıflardan oluşan matrisi değerlendirir.

    Sınıf numarası labels içindeki konumdur. Payda sıfırsa ilgili metrik
    sıfırdır. Örneği olmayan sınıflar da makro ortalamada eşit ağırlık alır.
    """
    if (
        not isinstance(labels, tuple)
        or not labels
        or any(not isinstance(name, str) or not name.strip() for name in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("Sınıf adları boş olamaz ve birbirinden farklı olmalı.")

    size = len(labels)
    matrix = [[0] * size for _ in labels]
    for actual, predicted in zip(y_true, y_pred, strict=True):
        matrix[_class_id(actual, size)][_class_id(predicted, size)] += 1
    total = sum(map(sum, matrix))
    if not total:
        raise ValueError("Değerlendirme en az bir örnek gerektirir.")

    correct = 0
    precision, recall, f1, support = {}, {}, {}, {}
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        correct += tp
        actual_count = sum(matrix[i])
        predicted_count = sum(row[i] for row in matrix)
        support[label] = actual_count
        precision[label] = tp / predicted_count if predicted_count else 0.0
        recall[label] = tp / actual_count if actual_count else 0.0
        denominator = actual_count + predicted_count
        f1[label] = 2 * tp / denominator if denominator else 0.0

    return {
        "accuracy": correct / total,
        "macro_f1": fsum(f1.values()) / size,
        "macro_precision": fsum(precision.values()) / size,
        "macro_recall": fsum(recall.values()) / size,
        "per_class_precision": precision,
        "per_class_recall": recall,
        "per_class_f1": f1,
        "confusion_matrix": matrix,
        "support": support,
    }
