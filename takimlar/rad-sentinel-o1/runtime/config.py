"""Takımın sabit model sözleşmesini ve akış ayarlarını yükler."""

from dataclasses import dataclass, fields
import json
import os
from pathlib import Path

from simulation.engine import interval_delta
from src.application.features import WINDOW_SIZE
from src.infrastructure.inference.contract import (
    CPU_PROVIDER, DEFAULT_ARTIFACTS, METADATA, MODEL, PREPROCESSING, ROOT, TIDL_PROVIDER,
)


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    model_path: Path = ROOT / MODEL
    metadata_path: Path = ROOT / METADATA
    preprocessing_path: Path = ROOT / PREPROCESSING
    execution_provider: str = CPU_PROVIDER
    window_size: int = WINDOW_SIZE
    stride: int = 1
    interval: float | None = None
    max_records: int | None = None
    output_format: str = "console"
    log_level: str = "WARNING"
    artifacts_path: Path = ROOT / DEFAULT_ARTIFACTS

    def __post_init__(self) -> None:
        names = {"cpu": CPU_PROVIDER, "tidl": TIDL_PROVIDER}
        if not isinstance(self.execution_provider, str):
            raise ValueError("Sağlayıcı metin olmalı.")
        provider = names.get(self.execution_provider, self.execution_provider)
        if provider not in (CPU_PROVIDER, TIDL_PROVIDER):
            raise ValueError("Sağlayıcı cpu veya tidl olmalı.")
        object.__setattr__(self, "execution_provider", provider)
        if type(self.window_size) is not int or self.window_size != WINDOW_SIZE:
            raise ValueError(f"Model tam {WINDOW_SIZE} gözlem gerektirir.")
        if type(self.stride) is not int or self.stride < 1:
            raise ValueError("Pencere adımı pozitif tam sayı olmalı.")
        if self.max_records is not None and (
            type(self.max_records) is not int or self.max_records < 1
        ):
            raise ValueError("Kayıt sınırı pozitif tam sayı olmalı.")
        if self.interval is not None:
            if type(self.interval) not in (int, float):
                raise ValueError("Örnekleme aralığı sayısal olmalı.")
            interval_delta(self.interval)
        if self.output_format not in ("console", "jsonl"):
            raise ValueError("Çıktı biçimi console veya jsonl olmalı.")
        if self.log_level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            raise ValueError("Geçersiz günlük düzeyi.")

    @classmethod
    def load(cls, path: Path | None, overrides: dict) -> "RuntimeConfig":
        """JSON içindeki yollar dosyaya, komut satırındakiler çalışma dizinine göredir."""
        values = {}
        if path is not None:
            values = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(values, dict) or values.keys() - {f.name for f in fields(cls)}:
                raise ValueError("Çalışma ayarları bilinmeyen alan içeriyor veya nesne değil.")
            for key in ("model_path", "metadata_path", "preprocessing_path", "artifacts_path"):
                if key in values:
                    if not isinstance(values[key], str) or not values[key].strip():
                        raise ValueError(f"{key} dosya yolu olmalı.")
                    values[key] = (path.parent / values[key]).resolve()
        settings = {}
        if "RAD_SENTINEL_PROVIDER" in os.environ:
            settings["execution_provider"] = os.environ["RAD_SENTINEL_PROVIDER"]
        directory = os.environ.get("RAD_SENTINEL_ARTIFACTS", "")
        if directory.strip():
            settings["artifacts_path"] = ROOT / directory
        return cls(**{**settings, **values, **overrides})
