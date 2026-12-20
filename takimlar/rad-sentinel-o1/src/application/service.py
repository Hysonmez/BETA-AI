"""Sensör okuma ve isteğe bağlı tahmin işlemleri."""

from dataclasses import dataclass

from ..domain import PredictionResult, SensorReading
from .ports import MeasurementRepository, ModelInferenceProvider, SensorProvider


@dataclass(frozen=True, slots=True, kw_only=True)
class MeasurementService:
    sensor: SensorProvider
    repository: MeasurementRepository
    inference: ModelInferenceProvider | None = None

    def collect_one(self) -> SensorReading | None:
        """Eksik alanları olan kayıtları da değiştirmeden saklar."""
        reading = self.sensor.read()
        if reading is not None:
            self.repository.append(reading)
        return reading

    def predict(self, reading: SensorReading) -> PredictionResult:
        """Yalnızca açıkça istendiğinde, sağlanan model üzerinden çalışır."""
        if self.inference is None:
            raise RuntimeError("Model çıkarım sağlayıcısı yapılandırılmadı.")
        result = self.inference.predict(reading)
        if result.reading is not reading:
            raise ValueError("Tahmin sonucu farklı bir ölçüm kaydına ait.")
        return result
