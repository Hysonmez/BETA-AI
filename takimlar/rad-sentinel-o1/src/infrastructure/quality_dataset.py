"""Sentetik kalite pencerelerini ve bağımsız hedef tablosunu salt okunur açar."""

from contextlib import closing
import csv
from itertools import islice
from pathlib import Path
import re
import stat

from simulation.engine import Sample
from simulation.files import read_samples
from src.application.features import WINDOW_SIZE


HEADER = ("dosya_adi", "sinif_no")
_SAMPLE_NAME = re.compile(r"ornek_[0-9]{5}\.csv")


def _entry(path: Path, *, folder: bool = False) -> Path:
    """Bağlantıları izlemeden beklenen türü doğrular. Windows junction da reddedilir."""
    try:
        info = path.lstat()
    except FileNotFoundError as error:
        raise ValueError(f"Veri kümesinde eksik yol: {path}") from error
    expected = stat.S_ISDIR if folder else stat.S_ISREG
    if not expected(info.st_mode) or (
        hasattr(info, "st_file_attributes")
        and info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError(f"Dosya türü uygun değil veya yol bir bağlantı: {path}")
    return path


def _samples(directory: Path) -> Path:
    _entry(directory, folder=True)
    return _entry(directory / "ornekler", folder=True)


def _check_name(name: str) -> None:
    if not isinstance(name, str) or not _SAMPLE_NAME.fullmatch(name):
        raise ValueError(f"Geçersiz örnek adı: {name!r}")


def read_index(directory: Path, labels: tuple[str, ...]) -> dict[str, int]:
    """Sınıf sırasını ve bire bir dosya eşlemesini doğrular. Etiket sırasını korur."""
    if not labels or isinstance(labels, str):
        raise ValueError("Modelin sınıf sırası gerekli.")
    if any(
        not isinstance(label, str) or not label.strip() or label.splitlines() != [label]
        for label in labels
    ) or len(set(labels)) != len(labels):
        raise ValueError("Sınıf adları tekil, boş olmayan metinler olmalı.")

    samples = _samples(directory)
    classes = _entry(directory / "siniflar.txt").read_text(encoding="utf-8")
    if classes != "\n".join(labels) + "\n":
        raise ValueError(f"{directory} sınıf sırası uyuşmuyor.")

    targets = {}
    class_ids = {str(i) for i in range(len(labels))}
    with _entry(directory / "etiketler.csv").open(encoding="utf-8", newline="") as file:
        rows = csv.reader(file, strict=True)
        try:
            if tuple(next(rows, [])) != HEADER:
                raise ValueError("Etiket başlığı geçersiz.")
            for row in rows:
                if len(row) != len(HEADER):
                    raise ValueError(f"Etiket satırı {rows.line_num} iki alan içermeli.")
                name, target = row
                _check_name(name)
                if name in targets:
                    raise ValueError(f"Yinelenen örnek adı: {name}")
                if target not in class_ids:
                    raise ValueError(f"Geçersiz sınıf numarası: {target}")
                targets[name] = int(target)
        except csv.Error as error:
            raise ValueError(f"Etiket CSV satırı {rows.line_num} bozuk.") from error

    files = {_entry(path).name for path in samples.iterdir()}
    if not targets or files != targets.keys():
        raise ValueError(f"{directory} örnekleri ile etiket tablosu bire bir eşleşmiyor.")
    return targets


def read_window(directory: Path, name: str) -> tuple[Sample, ...]:
    """Etiketi okumadan tek dosyadaki gözlemleri özgün sırada döndürür."""
    _check_name(name)
    path = _entry(_samples(directory) / name)
    with closing(read_samples(path)) as rows:
        # İlk fazla gözlemden sonra dosyanın geri kalanını belleğe almaya gerek yok.
        records = tuple(islice(rows, WINDOW_SIZE + 1))
    if len(records) != WINDOW_SIZE:
        raise ValueError(f"{name} tam olarak {WINDOW_SIZE} gözlem içermeli.")
    return records
