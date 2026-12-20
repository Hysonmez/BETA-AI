"""Çalışma profiline göre bağımlılıkları bir araya getirir."""

from collections.abc import Callable, Iterable

from ..application import (
    MeasurementRepository,
    MeasurementService,
    ModelInferenceProvider,
    SensorProvider,
)
from ..domain import SensorReading
from ..infrastructure import GemstoneSensorProvider, ReplaySensorProvider, SimulatedSensorProvider


def build_service(
    *,
    mode: str,
    repository: MeasurementRepository,
    generate: Callable[[], SensorReading | None] | None = None,
    readings: Iterable[SensorReading] | None = None,
    inference: ModelInferenceProvider | None = None,
) -> MeasurementService:
    """Yalnızca seçilen profile ait veri kaynağını kabul eder."""
    sensor: SensorProvider
    if mode == "simulation":
        if not callable(generate) or readings is not None:
            raise ValueError("Simülasyon için yalnızca generate işlevini sağlayın.")
        sensor = SimulatedSensorProvider(generate)
    elif mode == "replay":
        if readings is None or generate is not None:
            raise ValueError("Tekrar oynatma için yalnızca readings kaynağını sağlayın.")
        sensor = ReplaySensorProvider(readings)
    elif mode == "hardware":
        if readings is not None or generate is not None:
            raise ValueError("Donanım modunda alternatif veri kaynağı kullanılamaz.")
        sensor = GemstoneSensorProvider()
    else:
        raise ValueError(f"Bilinmeyen çalışma modu: {mode!r}")

    return MeasurementService(sensor=sensor, repository=repository, inference=inference)
