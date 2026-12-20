"""Eğitimden bağımsız, sabit parametrelerle çalışan pencere dönüşümü."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
from types import MappingProxyType

from .features import FEATURE_NAMES, INPUT_SHAPE, FeatureMatrix, Observation, extract_features


PREPROCESSING_VERSION = "1.0.0"
DATASET_VERSION = 1
# Her iki aşamada da aynı maske, aynı sütunun kullanılabilirliğini belirler.
SCALE_MASKS = MappingProxyType({
    "temperature_c": "temperature_numeric",
    "temperature_delta_c": "temperature_delta_available",
    "humidity_pct": None,
    "humidity_delta_pct": "has_previous",
    "pressure_hpa": None,
    "pressure_delta_hpa": "has_previous",
})


@dataclass(frozen=True, slots=True)
class Scale:
    mean: float
    scale: float
    count: int

    def __post_init__(self) -> None:
        if type(self.count) is not int or self.count <= 0:
            raise ValueError("Geçerli gözlem sayısı pozitif tam sayı olmalı.")
        for value in (self.mean, self.scale):
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError("Ölçek parametreleri sonlu sayı olmalı.")
        if self.scale <= 0:
            raise ValueError("Ölçek pozitif olmalı.")


def observed_channels(row: Mapping[str, float]) -> dict[str, float]:
    """Yer tutucuları dışarıda bırakır, ölçülmüş sıfırları korur."""
    return {
        name: row[name] for name, mask in SCALE_MASKS.items()
        if mask is None or row[mask] == 1.0
    }


@dataclass(frozen=True, slots=True)
class Preprocessor:
    training_seed: int
    training_windows: int
    scales: Mapping[str, Scale]

    def __post_init__(self) -> None:
        if type(self.training_seed) is not int or self.training_seed < 0:
            raise ValueError("Eğitim seed değeri geçersiz.")
        if type(self.training_windows) is not int or self.training_windows <= 0:
            raise ValueError("Eğitim penceresi sayısı geçersiz.")
        if self.scales.keys() != SCALE_MASKS.keys():
            raise ValueError("Ölçek sütunları sözleşmeyle uyuşmuyor.")
        object.__setattr__(self, "scales", MappingProxyType(dict(self.scales)))

    def to_dict(self) -> dict:
        return {
            "preprocessing_version": PREPROCESSING_VERSION,
            "training_dataset_version": DATASET_VERSION,
            "data_origin": "synthetic",
            "fit_split": "train",
            "training_seed": self.training_seed,
            "training_windows": self.training_windows,
            "input_shape": list(INPUT_SHAPE),
            "dtype": "float64",
            "feature_names": list(FEATURE_NAMES),
            "transformations": {
                "identity": [name for name in FEATURE_NAMES if name not in SCALE_MASKS],
                "ddof": 0,
                "masked_fill": 0.0,
                "constant_scale": 1.0,
                "zscore": {
                    name: {"mask": mask, **asdict(self.scales[name])}
                    for name, mask in SCALE_MASKS.items()
                },
            },
        }

    @classmethod
    def load(cls, path: Path) -> "Preprocessor":
        document = json.loads(path.read_text(encoding="utf-8"))
        try:
            params = document["transformations"]["zscore"]
            scales = {
                name: Scale(entry["mean"], entry["scale"], entry["count"])
                for name, entry in params.items()
            }
            processor = cls(document["training_seed"], document["training_windows"], scales)
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError("Ön işleme yapılandırması eksik veya bozuk.") from error
        # JSON türlerini de karşılaştır. Python sözlüklerinde True == 1 olur.
        actual = json.dumps(document, sort_keys=True, allow_nan=False)
        expected = json.dumps(processor.to_dict(), sort_keys=True, allow_nan=False)
        if actual != expected:
            raise ValueError("Ön işleme sözleşmesi uyuşmuyor.")
        return processor

    def prepare(self, records: Sequence[Observation]) -> FeatureMatrix:
        """Eğitim ve çıkarımın ortak giriş noktası. Satır eklemez veya sıralamaz."""
        if len(records) != INPUT_SHAPE[0]:
            raise ValueError(f"Pencere {INPUT_SHAPE[0]} gözlem içermeli.")
        return self.transform(extract_features(records), feature_names=FEATURE_NAMES)

    def transform(
        self, features: Sequence[Sequence[float]], *, feature_names: Sequence[str]
    ) -> FeatureMatrix:
        """Dışarıdan alınan ölçeklenmemiş matriste sütun sırası açıkça belirtilir."""
        if tuple(feature_names) != FEATURE_NAMES:
            raise ValueError("Özellik sırası sözleşmeyle uyuşmuyor.")
        if len(features) != INPUT_SHAPE[0] or any(len(row) != INPUT_SHAPE[1] for row in features):
            raise ValueError(f"Beklenen girdi boyutu {INPUT_SHAPE}.")

        result = []
        previous_numeric = 0.0
        for index, values in enumerate(features):
            if not all(type(value) is float for value in values):
                raise TypeError("Özellikler float olmalı.")
            if not all(map(isfinite, values)):
                raise ValueError("Özellikler sonlu olmalı.")
            row = dict(zip(FEATURE_NAMES, values))
            numeric = row["temperature_numeric"]
            if (
                row["has_previous"] != float(index > 0)
                or numeric not in (0.0, 1.0)
                or row["temperature_delta_available"] != previous_numeric * numeric
            ):
                raise ValueError("Özellik maskeleri tutarsız.")
            previous_numeric = numeric
            if index == 0 and (row["sequence_delta"] or row["elapsed_seconds"]):
                raise ValueError("İlk satırda sıra ve zaman farkı olamaz.")

            observed = observed_channels(row)
            for name, params in self.scales.items():
                if name in observed:
                    row[name] = (observed[name] - params.mean) / params.scale
                    if not isfinite(row[name]):
                        raise ValueError(f"{name} dönüşümü sonlu sonuç vermedi.")
                elif row[name] != 0.0:
                    raise ValueError(f"{name} için maskeli yer tutucu sıfır olmalı.")
            result.append(tuple(row[name] for name in FEATURE_NAMES))
        return tuple(result)
