"""Simülasyon, kayıt oynatma ve O1 erişimi için ayrı sensör sağlayıcıları."""

from collections.abc import Callable, Iterable
from dataclasses import replace

from ..application import SensorProvider
from ..domain import DataOrigin, SensorReading


class SimulatedSensorProvider(SensorProvider):
    """Sadece enjekte edilen simülasyon üreticisinden okur."""

    def __init__(self, generate: Callable[[], SensorReading | None]) -> None:
        self._generate = generate

    def read(self) -> SensorReading | None:
        reading = self._generate()
        if reading is None:
            return None
        if not isinstance(reading, SensorReading):
            raise TypeError("Simülasyon üreticisi SensorReading veya None döndürmeli.")
        if reading.data_origin not in (None, DataOrigin.SIMULATED):
            raise ValueError("Simülasyon üreticisi çelişkili bir veri kaynağı döndürdü.")
        return replace(reading, data_origin=DataOrigin.SIMULATED)


class ReplaySensorProvider(SensorProvider):
    """Sıralı kayıtlardan birer birer okur. Zamanı ve kaynağı korur."""

    def __init__(self, readings: Iterable[SensorReading]) -> None:
        self._readings = iter(readings)

    def read(self) -> SensorReading | None:
        try:
            reading = next(self._readings)
        except StopIteration:
            return None
        if not isinstance(reading, SensorReading):
            raise TypeError("Tekrar oynatma akışında SensorReading bekleniyor.")
        return reading


class GemstoneSensorProvider(SensorProvider):
    """Fiziksel sürücü bağlanana kadar hiçbir donanım erişimi yapmaz."""

    def read(self) -> SensorReading:
        raise NotImplementedError("Gemstone O1 sensör sürücüsü henüz uygulanmadı.")
