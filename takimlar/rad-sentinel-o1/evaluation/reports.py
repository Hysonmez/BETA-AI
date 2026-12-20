"""Resmî sonuç ancak tüm çıktılar hazır olduğunda görünür hale gelir."""

import csv
from dataclasses import asdict, fields
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .jury_evaluator import Evaluation, SampleResult


_FILES = ("predictions.csv", "evaluation_details.json", "sonuc.json")


def output_directory(directory: Path, dataset: Path) -> Path:
    """Girdi ağacına yazmaz. Önceki koşunun raporlarını değiştirmez."""
    path = directory.absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Çıktı yolunda sembolik bağlantı bulunamaz.")
    path = path.resolve()
    if path.is_relative_to(dataset.resolve()):
        raise ValueError("Çıktı dizini test kümesinin içinde olamaz.")
    path.mkdir(parents=True, exist_ok=True)
    _check_destinations(path)
    return path


def _check_destinations(path: Path) -> None:
    for name in _FILES:
        if (path / name).exists() or (path / name).is_symlink():
            raise FileExistsError(f"{name} zaten var. Yeni bir çıktı dizini kullanın.")


def _json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(payload, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def publish(directory: Path, result: Evaluation, context: dict) -> None:
    """Aynı dosya sisteminde hazırlanır. Son yeniden adlandırma başarı işaretidir."""
    with TemporaryDirectory(dir=directory, prefix=".jury-") as staging:
        work = Path(staging)
        with (work / _FILES[0]).open("x", encoding="utf-8", newline="") as file:
            columns = [f.name for f in fields(SampleResult)]
            writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            for row in result.predictions:
                writer.writerow(asdict(row))
        _json(work / _FILES[1], {
            **context, "metrics": result.metrics, "performance": result.performance,
        })
        _json(work / _FILES[2], result.official_result())
        # Aynı dizini kullanan iki süreç birbirinin raporlarını yayımlayamaz.
        lock = directory / ".jury-publish"
        lock.mkdir()
        try:
            _check_destinations(directory)
            for name in _FILES:
                (work / name).replace(directory / name)
        finally:
            lock.rmdir()
