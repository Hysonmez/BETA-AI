"""Tek ölçüm sözleşmesini, kayıpsız bir gözlem penceresiyle genişletir."""

from collections import deque
from dataclasses import dataclass

from ..domain import DataOrigin, PredictionResult, SensorReading
from .features import WINDOW_SIZE, Observation


@dataclass(frozen=True, slots=True, kw_only=True)
class EnvironmentalWindow(SensorReading):
    """Mevcut sıradaki gözlemleri taşır. Skaler ölçümlerden eksik alan üretmez."""

    observations: tuple[Observation, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.observations, tuple):
            raise TypeError("Pencere gözlemleri tuple olmalı.")
        if len(self.observations) != WINDOW_SIZE:
            raise ValueError(f"Tam olarak {WINDOW_SIZE} gözlem gerekli.")


@dataclass(frozen=True, slots=True, kw_only=True)
class WindowPrediction(PredictionResult):
    """Sınıf indeksi value alanındadır. Ham skorlar olasılık değildir."""

    class_label: str
    logits: tuple[float, ...]


class SlidingWindow:
    """Adım, özgün sıra numarasıyla değil, alınan gözlem sayısıyla ilerler."""

    def __init__(self, *, stride: int = 1, origin: DataOrigin) -> None:
        if type(stride) is not int or stride < 1:
            raise ValueError("Pencere adımı pozitif tam sayı olmalı.")
        self._stride = stride
        self._origin = origin
        self._buffer: deque[Observation] = deque(maxlen=WINDOW_SIZE)
        self._remaining = WINDOW_SIZE

    def __len__(self) -> int:
        return len(self._buffer)

    def push(self, observation: Observation) -> EnvironmentalWindow | None:
        self._buffer.append(observation)
        self._remaining -= 1
        if self._remaining:
            return None
        self._remaining = self._stride
        return EnvironmentalWindow(observations=tuple(self._buffer), data_origin=self._origin)
