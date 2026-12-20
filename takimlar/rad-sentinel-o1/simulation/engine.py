"""Saatten ve donanımdan bağımsız sentetik çevre kayıtları."""

from collections.abc import Generator, Iterator
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from enum import Enum
from itertools import count, islice
from math import isfinite
from random import Random


DEFAULT_START = datetime(2026, 1, 1, tzinfo=timezone.utc)


def parse_timestamp(text: str) -> datetime:
    """Ofsetsiz zamanları yerel saat dilimiyle tamamlamaz."""
    if not isinstance(text, str):
        raise ValueError("Zaman damgası metin olmalı.")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    stamp = datetime.fromisoformat(text)
    if stamp.utcoffset() is None:
        raise ValueError("Zaman damgası UTC ofseti veya Z içermeli.")
    return stamp


def interval_delta(seconds: float) -> timedelta:
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("Örnek aralığı pozitif ve sonlu olmalı.")
    delta = timedelta(seconds=seconds)
    if not delta:
        raise ValueError("Örnek aralığı en az bir mikrosaniye olmalı.")
    return delta


@dataclass(frozen=True, slots=True)
class Sample:
    """Bir zaman adımı. Hatalı tip deneyi yalnızca sıcaklık alanını etkiler."""

    sequence: int
    timestamp: str
    temperature_c: float | str
    humidity_pct: float
    pressure_hpa: float
    device_status: str
    source_status: str
    sensor_id: str = "env-sim-01"
    data_origin: str = "synthetic"

    def __post_init__(self) -> None:
        if self.data_origin != "synthetic":
            raise ValueError("Simülatör yalnızca synthetic etiketli kayıtları kabul eder.")
        if type(self.sequence) is not int or self.sequence < 1:
            raise ValueError("Sıra numarası pozitif bir tam sayı olmalı.")
        parse_timestamp(self.timestamp)
        if not isinstance(self.sensor_id, str) or not self.sensor_id.strip():
            raise ValueError("Sensör kimliği boş olamaz.")
        if self.device_status not in ("ok", "low_battery"):
            raise ValueError("Bilinmeyen cihaz durumu.")
        if self.source_status not in ("online", "delayed"):
            raise ValueError("Bilinmeyen veri kaynağı durumu.")
        for field in ("temperature_c", "humidity_pct", "pressure_hpa"):
            value = getattr(self, field)
            if field == "temperature_c" and value == "invalid":
                continue
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"{field} sonlu bir sayı olmalı.")


class Fault(str, Enum):
    MISSING = "missing"
    DUPLICATE = "duplicate"
    WRONG_TYPE = "wrong_type"
    TIMESTAMP = "timestamp"


@dataclass(frozen=True, slots=True)
class EnvironmentalSensorSimulator:
    """Her üretim çağrısı aynı başlangıç durumundan başlar."""

    seed: int
    start: datetime = DEFAULT_START
    interval: float = 1.0

    def __post_init__(self) -> None:
        if type(self.seed) is not int:
            raise ValueError("Seed bir tam sayı olmalı.")
        if self.start.utcoffset() is None:
            raise ValueError("Başlangıç zamanı saat dilimi içermeli.")
        interval_delta(self.interval)

    def generate(self, count: int) -> Iterator[Sample]:
        if type(count) is not int or count < 1:
            raise ValueError("Örnek sayısı pozitif bir tam sayı olmalı.")
        yield from islice(self.stream(), count)

    def stream(self) -> Generator[Sample, None, None]:
        """Sıra numarasını ve rastgele sayı üreticisini sıfırlamadan devam eder."""
        rng = Random(self.seed)
        start = self.start.astimezone(timezone.utc)
        step = interval_delta(self.interval)
        # Küçük adımlı değişim yalnızca yazılım testleri içindir.
        temperature = rng.uniform(18, 26)
        humidity = rng.uniform(35, 65)
        pressure = rng.uniform(995, 1025)
        for index in count():
            temperature = min(35.0, max(5.0, temperature + rng.uniform(-0.15, 0.15)))
            humidity = min(100.0, max(0.0, humidity + rng.uniform(-0.4, 0.4)))
            pressure = min(1050.0, max(950.0, pressure + rng.uniform(-0.08, 0.08)))
            yield Sample(
                sequence=index + 1,
                timestamp=(start + index * step).isoformat(),
                temperature_c=round(temperature, 2),
                humidity_pct=round(humidity, 2),
                pressure_hpa=round(pressure, 2),
                device_status="low_battery" if rng.random() < 0.05 else "ok",
                source_status="delayed" if rng.random() < 0.1 else "online",
            )

    def apply_fault(self, sample: Sample, fault: Fault | None) -> tuple[Sample, ...]:
        """Özgün sıra numarasını ve üreticinin rastgele sayı dizisini korur."""
        if fault is None:
            return (sample,)
        if fault == Fault.MISSING:
            return ()
        if fault == Fault.DUPLICATE:
            return (sample, sample)
        if fault == Fault.WRONG_TYPE:
            return (replace(sample, temperature_c="invalid"),)
        if fault == Fault.TIMESTAMP:
            shifted = parse_timestamp(sample.timestamp) - 2 * interval_delta(self.interval)
            return (replace(sample, timestamp=shifted.isoformat()),)
        raise ValueError(f"Bilinmeyen hata türü: {fault}")
