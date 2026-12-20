"""Çevresel kayıtların zamanlaması ve uygulama katmanına aktarımı."""

from collections.abc import Callable, Iterable, Iterator
from time import monotonic, sleep

from src.domain import DataOrigin, EnvironmentalReading

from .engine import Sample, interval_delta, parse_timestamp


def paced(
    samples: Iterable[Sample],
    interval: float,
    *,
    clock: Callable[[], float] = monotonic,
    wait: Callable[[float], None] = sleep,
) -> Iterator[Sample]:
    """Sıra numarasıyla zamanlar. Bozuk zaman damgaları beklemeyi değiştirmez."""
    step = interval_delta(interval).total_seconds()
    first = None
    for sample in samples:
        if first is None:
            first = sample.sequence
            start = clock()
        else:
            delay = start + (sample.sequence - first) * step - clock()
            if delay > 0:
                wait(delay)
        yield sample


def environmental_readings(samples: Iterable[Sample]) -> Iterator[EnvironmentalReading]:
    """Sayısal örnekleri mevcut sensör arayüzü için ayrı ölçümlere dönüştürür."""
    for sample in samples:
        if isinstance(sample.temperature_c, str):
            raise ValueError(f"{sample.sequence}. örnek sayısal olmayan sıcaklık içeriyor.")
        stamp = parse_timestamp(sample.timestamp)
        for kind, value, unit in (
            ("temperature", sample.temperature_c, "°C"),
            ("humidity", sample.humidity_pct, "%"),
            ("pressure", sample.pressure_hpa, "hPa"),
        ):
            yield EnvironmentalReading(
                timestamp=stamp,
                sensor_id=sample.sensor_id,
                measurement_type=kind,
                value=value,
                unit=unit,
                data_origin=DataOrigin.SIMULATED,
            )
