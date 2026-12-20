"""Önce bağımsız oturumları ayırır, sonra her oturumda etiketli pencereler üretir."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from random import Random

from simulation.engine import DEFAULT_START, EnvironmentalSensorSimulator, Fault, Sample
from src.application.features import WINDOW_SIZE


LABELS = (
    "valid_record",
    "missing_record",
    "duplicate_record",
    "invalid_format",
    "timestamp_inconsistent",
)
FAULTS = (None, Fault.MISSING, Fault.DUPLICATE, Fault.WRONG_TYPE, Fault.TIMESTAMP)
SPLITS = {"train": 32, "validation": 4, "test": 4}
WINDOW = WINDOW_SIZE
STRIDE = WINDOW + 1  # Kayıp olduğunda son gözlem pencereyi tamamlar.
WINDOWS_PER_SESSION = 50
DEFAULT_SEED = 20261220


@dataclass(frozen=True, slots=True)
class Session:
    number: int
    split: str
    seed: int
    start: datetime

    @property
    def name(self) -> str:
        return f"session_{self.number:03d}"

    def simulator(self) -> EnvironmentalSensorSimulator:
        return EnvironmentalSensorSimulator(seed=self.seed, start=self.start)


def sessions(seed: int) -> Iterator[Session]:
    if type(seed) is not int or seed < 0:
        raise ValueError("Ana seed negatif olmayan bir tam sayı olmalı.")
    numbers = list(range(sum(SPLITS.values())))
    Random(f"partition/{seed}").shuffle(numbers)
    for split, count in SPLITS.items():
        for _ in range(count):
            number = numbers.pop()
            # Oturum numarası için iki basamak ayır. Komşu ana seed'ler de ayrık kalır.
            yield Session(number, split, seed * 100 + number, DEFAULT_START + timedelta(days=number))


def windows(
    session: Session, originals: Sequence[Sample]
) -> Iterator[tuple[str, int, tuple[Sample, ...]]]:
    """İşlem adını yalnızca hedef olarak kullanır. Her özgün satır tek bloğa aittir."""
    if len(originals) != STRIDE * WINDOWS_PER_SESSION:
        raise ValueError(f"{session.name} için özgün kayıt sayısı uyuşmuyor.")
    simulator = session.simulator()
    rng = Random(f"faults/{session.seed}")
    if WINDOWS_PER_SESSION % len(LABELS):
        raise ValueError("Oturum başına pencere sayısı sınıf sayısının katı olmalı.")
    targets = list(range(len(LABELS))) * (WINDOWS_PER_SESSION // len(LABELS))
    rng.shuffle(targets)
    for index, target in enumerate(targets):
        start = index * STRIDE
        block = tuple(originals[start : start + STRIDE])
        position = rng.randrange(1, WINDOW - 1)
        edited = simulator.apply_fault(block[position], FAULTS[target])
        observed = block[:position] + edited + block[position + 1 :]
        file_id = session.number * WINDOWS_PER_SESSION + index + 1
        yield f"ornek_{file_id:05d}.csv", target, observed[:WINDOW]
