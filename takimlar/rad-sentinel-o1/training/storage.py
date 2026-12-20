"""Hedef tablosunu sensör pencerelerinden ayrı tutan veri kümesi düzeni."""

from collections.abc import Iterator, Sequence
import json
from pathlib import Path

from simulation.engine import Sample
from simulation.files import open_writer
from src.application.features import FEATURE_NAMES, FeatureMatrix, extract_features
from src.application.preprocessing import DATASET_VERSION, Preprocessor
from src.infrastructure.quality_dataset import HEADER, read_index as _read_index, read_window

from .sessions import LABELS, SPLITS, WINDOW, Session


ROOT = Path(__file__).resolve().parents[1]
LOCAL = Path("data/quality")
REPORT = Path("docs/dataset_report.json")
CLASSES = "\n".join(LABELS) + "\n"


def split_path(root: Path, split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Bilinmeyen küme: {split}")
    return root / "test-seti" if split == "test" else root / LOCAL / split


def source_path(root: Path, session: Session) -> Path:
    return root / LOCAL / "originals" / session.split / f"{session.name}.csv"


def save_text(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Mevcut dosya farklı, üzerine yazılmadı: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(text)


def save_records(path: Path, records: Sequence[Sample]) -> None:
    # Var olan örnekler değiştirilmez. Bütünlük denetimi içeriklerini de karşılaştırır.
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_writer(path) as write:
        for record in records:
            write(record)


def save_index(directory: Path, targets: dict[str, int]) -> None:
    save_text(directory / "siniflar.txt", CLASSES)
    rows = [",".join(HEADER), *(f"{name},{targets[name]}" for name in sorted(targets))]
    save_text(directory / "etiketler.csv", "\n".join(rows) + "\n")


def read_index(directory: Path) -> dict[str, int]:
    return _read_index(directory, LABELS)


def training_metadata(root: Path) -> tuple[int, int]:
    """Ortak şemayı doğrular. Yalnızca ana seed ve eğitim penceresi sayısını döndürür."""
    report = json.loads((root / REPORT).read_text(encoding="utf-8"))
    if (
        not isinstance(report, dict)
        or type(report.get("version")) is not int
        or report["version"] != DATASET_VERSION
        or report.get("feature_names") != list(FEATURE_NAMES)
        or type(report.get("window_length")) is not int
        or report["window_length"] != WINDOW
        or report.get("data_origin") != "synthetic"
    ):
        raise ValueError("Veri kümesi sürümü veya özellik sözleşmesi uyuşmuyor.")
    try:
        seed = report["seed"]
        count = report["splits"]["train"]["examples"]
    except (TypeError, KeyError) as error:
        raise ValueError("Eğitim kümesinin sürüm bilgileri eksik.") from error
    if type(seed) is not int or seed < 0 or type(count) is not int or count <= 0:
        raise ValueError("Eğitim kümesinin seed veya pencere sayısı geçersiz.")
    return seed, count


def load_split(
    split: str, root: Path = ROOT, *, preprocessor: Preprocessor | None = None
) -> Iterator[tuple[FeatureMatrix, int]]:
    """X ve y ayrı kalır. Ön işlemci verilmezse Aşama 4'ün ham özellikleri döner."""
    directory = split_path(root, split)
    prepare = extract_features
    if preprocessor is not None:
        if training_metadata(root) != (preprocessor.training_seed, preprocessor.training_windows):
            raise ValueError("Ön işlemci farklı bir eğitim kümesine ait.")
        prepare = preprocessor.prepare
    for name, target in read_index(directory).items():
        yield prepare(read_window(directory, name)), target
