"""Bir saniye aralıklı pencereler için öğrenimsiz kayıt bütünlüğü kuralları."""

from math import prod

import numpy as np

from src.application.features import FEATURE_NAMES, INPUT_SHAPE
from training.sessions import LABELS


_COLUMN = {name: i for i, name in enumerate(FEATURE_NAMES)}
_LEVELS = [_COLUMN[name] for name in ("temperature_c", "humidity_pct", "pressure_hpa")]


def _classify(window: np.ndarray) -> str:
    # İlk satırın sıra ve zaman farkları yer tutucudur.
    steps = window[1:, _COLUMN["sequence_delta"]]
    seconds = window[1:, _COLUMN["elapsed_seconds"]]
    numeric = window[:, _COLUMN["temperature_numeric"]]
    if not np.all((numeric == 0) | (numeric == 1)):
        raise ValueError("Sıcaklık maskesi ikili olmalı.")

    bad_types = np.count_nonzero(numeric == 0)
    jumps = np.flatnonzero(steps != 1)
    if not jumps.size:
        if np.all(seconds == 1):
            if bad_types == 0:
                return "valid_record"
            if bad_types == 1:
                return "invalid_format"
        elif bad_types == 0:
            return "timestamp_inconsistent"
    elif jumps.size == 1 and bad_types == 0 and np.array_equal(steps, seconds):
        i = jumps[0]
        if steps[i] > 1:
            return "missing_record"
        if steps[i] == 0 and np.array_equal(window[i, _LEVELS], window[i + 1, _LEVELS]):
            return "duplicate_record"
    raise ValueError("Pencerede birden fazla hata veya tanımsız bir kayıt örüntüsü var.")


class RuleBasedBaseline:
    """Ön işlenmiş, satır sırasıyla düzleştirilmiş pencereleri sınıflandırır."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not isinstance(X, np.ndarray) or X.dtype != np.float64:
            raise TypeError("Girdi float64 türünde NumPy dizisi olmalı.")
        if X.ndim != 2 or X.shape[1] != prod(INPUT_SHAPE):
            raise ValueError(f"Beklenen girdi boyutu (n, {prod(INPUT_SHAPE)}).")
        if not np.isfinite(X).all():
            raise ValueError("Girdi sonlu değerlerden oluşmalı.")
        windows = X.reshape((len(X), *INPUT_SHAPE), order="C")
        return np.array([LABELS.index(_classify(window)) for window in windows], dtype=np.int64)
