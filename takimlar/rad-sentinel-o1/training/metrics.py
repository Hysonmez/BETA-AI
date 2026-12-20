"""Eğitim raporlarının mevcut sınıf sırasını ve alanlarını korur."""

from collections.abc import Iterable

from src.application.metrics import classification_metrics as _classification_metrics

from .sessions import LABELS


def classification_metrics(y_true: Iterable[int], y_pred: Iterable[int]) -> dict:
    result = _classification_metrics(y_true, y_pred, labels=LABELS)
    del result["per_class_precision"], result["per_class_recall"]
    return result
