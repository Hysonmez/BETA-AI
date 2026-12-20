"""Kısa bilgisayar denemeleri için bellekte tutulan ölçüm kayıtları."""

from ..application import MeasurementRepository
from ..domain import SensorReading


class InMemoryMeasurementRepository(MeasurementRepository):
    def __init__(self) -> None:
        self._readings: list[SensorReading] = []

    def append(self, reading: SensorReading) -> None:
        self._readings.append(reading)

    @property
    def readings(self) -> tuple[SensorReading, ...]:
        """Kayıtların o anki sırasını, iç listeyi paylaşmadan döndürür."""
        return tuple(self._readings)
