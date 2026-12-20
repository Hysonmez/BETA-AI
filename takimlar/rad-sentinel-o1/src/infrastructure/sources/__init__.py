"""Kesilebilir sentetik akış ve dosya kaynakları."""

from collections.abc import Generator
from contextlib import closing
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from threading import Event
from typing import ClassVar

from simulation.engine import EnvironmentalSensorSimulator, Sample, interval_delta
from simulation.files import read_samples, replay_interval
from simulation.stream import paced
from ..inference.contract import ROOT


__all__ = ["SyntheticStreamSource", "CSVReplaySource", "JSONReplaySource"]
SampleStream = Generator[Sample, None, None]


def _controlled(samples: SampleStream, stop: Event, delay: float | None) -> SampleStream:
    """Durdurma isteğinden sonra başka kayıt okumaz veya bekleyen kaydı yayımlamaz."""
    with closing(samples):
        rows = samples if delay is None else paced(samples, delay, wait=stop.wait)
        while not stop.is_set():
            try:
                sample = next(rows)
            except StopIteration:
                return
            if stop.is_set():
                return
            yield sample


@dataclass(frozen=True, slots=True)
class SyntheticStreamSource:
    seed: int
    interval: float = 1.0
    realtime: bool = False

    @property
    def source_id(self) -> str:
        return f"synthetic:seed={self.seed}"

    def stream(self, stop: Event) -> SampleStream:
        simulator = EnvironmentalSensorSimulator(seed=self.seed, interval=self.interval)
        return _controlled(simulator.stream(), stop, self.interval if self.realtime else None)


@dataclass(frozen=True, slots=True)
class _ReplaySource:
    path: Path
    interval: float | None = None
    realtime: bool = False
    suffix: ClassVar[str]
    source_id: str = field(init=False)

    def __post_init__(self) -> None:
        path = self.path.resolve()
        for reserved in (ROOT / "test-seti", ROOT / "data/quality/originals/test"):
            if path.is_relative_to(reserved):
                raise ValueError("Bağımsız test kayıtları akış kaynağı olarak kullanılamaz.")
        if self.path.suffix.lower() != self.suffix:
            raise ValueError(f"Tekrar oynatma kaynağı {self.suffix} dosyası gerektirir.")
        if self.interval is not None:
            interval_delta(self.interval)
        # Aynı adlı dosyaları, tam yerel dizin yolunu yayımlamadan ayırt eder.
        key = sha256(str(path).encode("utf-8")).hexdigest()[:16]
        object.__setattr__(self, "source_id", f"{self.suffix[1:]}:{self.path.name}:{key}")

    def stream(self, stop: Event) -> SampleStream:
        if stop.is_set():
            return
        delay = None
        if self.realtime:
            delay = self.interval if self.interval is not None else replay_interval(self.path)
        yield from _controlled(read_samples(self.path), stop, delay)


class CSVReplaySource(_ReplaySource):
    suffix = ".csv"


class JSONReplaySource(_ReplaySource):
    suffix = ".json"
