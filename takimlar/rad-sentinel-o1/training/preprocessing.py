"""Yalnızca sentetik eğitim oturumlarından sabit ön işleme parametreleri üretir."""

import argparse
import csv
import json
from math import fsum, sqrt
from pathlib import Path

from src.application.features import FEATURE_NAMES, extract_features
from src.application.preprocessing import SCALE_MASKS, Preprocessor, Scale, observed_channels

from .integrity import verified_training_windows
from .storage import ROOT, save_text, training_metadata


CONFIG = Path("configs/preprocessing.json")


def population_scale(values: list[float]) -> Scale:
    """Tüm geçerli satırları eşit ağırlıkla sayar. Sabit sütunu yalnızca merkezler."""
    if not values:
        raise ValueError("Ölçek için gözlem yok.")
    count = len(values)
    if min(values) == max(values):
        return Scale(values[0], 1.0, count)
    mean = fsum(values) / count
    variance = fsum((x - mean) * (x - mean) for x in values) / count
    return Scale(mean, sqrt(variance), count)


def fit_training(root: Path = ROOT) -> Preprocessor:
    """Küme seçimi sabittir. Doğrulama ve test dosyalarına başvurmaz."""
    seed, expected = training_metadata(root)
    columns = {name: [] for name in SCALE_MASKS}
    count = 0
    for records in verified_training_windows(root, seed):
        for row in extract_features(records):
            for name, value in observed_channels(dict(zip(FEATURE_NAMES, row))).items():
                columns[name].append(value)
        count += 1
    if count != expected:
        raise ValueError("Eğitim penceresi sayısı raporla uyuşmuyor.")
    scales = {name: population_scale(values) for name, values in columns.items()}
    return Preprocessor(seed, count, scales)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentetik eğitim verisinin ön işlemesi")
    parser.add_argument("command", choices=("fit", "check"))
    args = parser.parse_args()
    path = ROOT / CONFIG
    try:
        processor = fit_training()
        if args.command == "fit":
            save_text(path, json.dumps(processor.to_dict(), indent=2, allow_nan=False) + "\n")
        if Preprocessor.load(path) != processor:
            raise ValueError("Kayıtlı parametreler eğitim verisiyle uyuşmuyor.")
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(f"{CONFIG.as_posix()} doğrulandı. {processor.training_windows} sentetik eğitim penceresi.")
    for name, params in processor.scales.items():
        print(name, params.count, "değer")


if __name__ == "__main__":
    main()
