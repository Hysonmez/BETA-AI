"""Donanımdan ve model çalıştırıcısından bağımsız, değişmez veri kayıtları."""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class DataOrigin(str, Enum):
    """Ölçümün ilk kaynağı. Tekrar oynatma bu kaynağı değiştirmez."""

    PHYSICAL = "physical"
    SIMULATED = "simulated"


@dataclass(frozen=True, slots=True, kw_only=True)
class SensorReading:
    """Tek bir ham ölçüm. Kaynakta bulunmayan bilgiler None olarak kalır."""

    timestamp: datetime | None = None
    sensor_id: str | None = None
    measurement_type: str | None = None
    value: float | None = None
    unit: str | None = None
    data_origin: DataOrigin | None = None
    calibration_status: str | None = None
    measurement_uncertainty: float | None = None


class EnvironmentalReading(SensorReading):
    """Sıcaklık veya nem gibi tek bir çevresel değişkenin ölçümü."""

    __slots__ = ()


@dataclass(frozen=True, slots=True)
class DataQualityResult:
    """Ham kaydı değiştirmeden o kayda bağlanan kalite bulguları."""

    reading: SensorReading
    score: float | None = None
    issues: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Bir kayda ilişkin model tahmini ve tahminin kendi belirsizliği."""

    reading: SensorReading
    model_id: str | None = None
    value: float | None = None
    uncertainty: float | None = None


@dataclass(frozen=True, slots=True)
class DeviceStatus:
    """Bağlantı bilgisi yoksa connected alanı None olarak kalır."""

    device_id: str | None = None
    timestamp: datetime | None = None
    connected: bool | None = None
    detail: str | None = None
