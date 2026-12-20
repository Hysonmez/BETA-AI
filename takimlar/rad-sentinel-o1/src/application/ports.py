"""Uygulamanın dış dünyadan beklediği en küçük sözleşmeler."""

from abc import ABC, abstractmethod

from ..domain import PredictionResult, SensorReading


class SensorProvider(ABC):
    @abstractmethod
    def read(self) -> SensorReading | None:
        """Bir kayıt döndürür. Kayıt yoksa None, erişim hatasında istisna üretir."""


class MeasurementRepository(ABC):
    @abstractmethod
    def append(self, reading: SensorReading) -> None:
        """Ham kaydı olduğu gibi ekler. Yazma hatasını çağırana bildirir."""


class ModelInferenceProvider(ABC):
    @abstractmethod
    def predict(self, reading: SensorReading) -> PredictionResult:
        """Yerel modelin sonucunu aynı girdi nesnesine bağlı olarak döndürür."""
