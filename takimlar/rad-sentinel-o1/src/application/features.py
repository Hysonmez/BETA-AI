"""Bir gözlem penceresinden kimlik ve hedeften bağımsız sayısal girdiler çıkarır."""

from collections.abc import Sequence
from datetime import datetime
from math import isfinite
from typing import Protocol


class Observation(Protocol):
    """Çıkarıcının okuyabildiği beş alan."""

    @property
    def sequence(self) -> int: ...

    @property
    def timestamp(self) -> str: ...

    @property
    def temperature_c(self) -> float | str | None: ...

    @property
    def humidity_pct(self) -> float: ...

    @property
    def pressure_hpa(self) -> float: ...


FEATURE_NAMES = (
    "has_previous",
    "sequence_delta",
    "elapsed_seconds",
    "temperature_numeric",
    "temperature_c",
    "temperature_delta_available",
    "temperature_delta_c",
    "humidity_pct",
    "humidity_delta_pct",
    "pressure_hpa",
    "pressure_delta_hpa",
)
WINDOW_SIZE = 6
INPUT_SHAPE = (WINDOW_SIZE, len(FEATURE_NAMES))
FeatureMatrix = tuple[tuple[float, ...], ...]


def _difference(current: float, previous: float | None) -> float:
    return float(current - previous) if previous is not None else 0.0


def extract_features(records: Sequence[Observation]) -> FeatureMatrix:
    """Girdi sırasını ve zaman farkının işaretini korur.

    İlk satırda has_previous ve tüm farklar sıfırdır. Sayısal olmayan
    sıcaklığın ve hesaplanamayan sıcaklık farkının yerini sıfır tutar.
    İlgili maskenin sıfır olması bu yer tutucuları gerçek sıfırlardan ayırır.
    """
    rows = []
    previous_sequence = None
    previous_time = None
    previous_temperature = None
    previous_humidity = None
    previous_pressure = None
    for record in records:
        try:
            sequence, text = record.sequence, record.timestamp
            value, humidity, pressure = record.temperature_c, record.humidity_pct, record.pressure_hpa
        except AttributeError as error:
            raise ValueError("Gözlem veya zorunlu alan eksik.") from error
        if type(sequence) is not int or not isinstance(text, str):
            raise TypeError("Sıra tam sayı, zaman damgası metin olmalı.")
        if type(humidity) not in (int, float) or type(pressure) not in (int, float):
            raise TypeError("Nem ve basınç sayısal olmalı.")
        if value is not None and type(value) not in (int, float, str):
            raise TypeError("Sıcaklık sayı, metin veya None olmalı.")
        stamp = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
        if stamp.utcoffset() is None:
            raise ValueError("Zaman damgası saat dilimi içermeli.")
        temperature = float(value) if type(value) in (int, float) else None
        delta = None
        if temperature is not None and previous_temperature is not None:
            delta = temperature - previous_temperature

        elapsed = (stamp - previous_time).total_seconds() if previous_time is not None else 0.0
        values = {
            "has_previous": float(previous_sequence is not None),
            "sequence_delta": _difference(sequence, previous_sequence),
            "elapsed_seconds": elapsed,
            "temperature_numeric": float(temperature is not None),
            "temperature_c": temperature if temperature is not None else 0.0,
            "temperature_delta_available": float(delta is not None),
            "temperature_delta_c": delta if delta is not None else 0.0,
            "humidity_pct": float(humidity),
            "humidity_delta_pct": _difference(humidity, previous_humidity),
            "pressure_hpa": float(pressure),
            "pressure_delta_hpa": _difference(pressure, previous_pressure),
        }
        row = tuple(values[name] for name in FEATURE_NAMES)
        if not all(map(isfinite, row)):
            raise ValueError("Model girdileri sonlu olmalı.")
        rows.append(row)
        previous_sequence, previous_time, previous_temperature = sequence, stamp, temperature
        previous_humidity, previous_pressure = humidity, pressure
    return tuple(rows)
