"""Kullanıcı seçeneklerini mevcut sentetik akış ve oynatma kaynaklarına bağlar."""

from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from runtime.config import RuntimeConfig
from runtime.runner import replay_source
from simulation.engine import EnvironmentalSensorSimulator, Fault
from simulation.stream import paced
from src.application.inference_orchestrator import StreamObservation, StreamSource
from src.infrastructure.inference.contract import ROOT
from src.infrastructure.sources import SyntheticStreamSource


@dataclass(frozen=True)
class Session:
    count: int
    interval: float
    seed: int | None = None
    fault: Fault | None = None
    fault_at: int | None = None
    format: str = "simulation"
    content: str | None = None

    @classmethod
    def parse(cls, body: dict) -> "Session":
        if not isinstance(body, dict):
            raise ValueError("JSON nesnesi gerekli.")
        fmt = body.get("format", "simulation")
        if fmt not in ("simulation", "csv", "json"):
            raise ValueError("Simülasyon, CSV veya JSON seçin.")
        fields = {"format", "interval", "count"}
        fields.update(("seed", "fault", "fault_at") if fmt == "simulation" else ("content",))
        if body.keys() - fields:
            raise ValueError("Desteklenmeyen oturum alanı.")
        count = body.get("count", 3600)
        delay = body.get("interval", 1)
        if type(count) is not int or not 1 <= count <= 100_000:
            raise ValueError("Kayıt sayısı 1–100000 arasında bir tam sayı olmalı.")
        if type(delay) not in (int, float) or not 0.05 <= delay <= 60:
            raise ValueError("Örnek aralığı 0,05–60 saniye arasında olmalı.")
        if fmt != "simulation":
            text = body.get("content")
            if not isinstance(text, str) or not text.strip() or len(text.encode()) > 2_097_152:
                raise ValueError("Boş olmayan bir CSV veya JSON içeriği gerekli (en çok 2 MiB).")
            return cls(count, delay, format=fmt, content=text)
        seed = body.get("seed", 42)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Seed 0–4294967295 arasında bir tam sayı olmalı.")
        fault = body.get("fault")
        at = body.get("fault_at")
        if fault is None and at is None:
            return cls(count, delay, seed)
        if fault not in tuple(f.value for f in Fault) or type(at) is not int or not 1 <= at <= count:
            raise ValueError("Geçerli bir kayıt hatası ve özgün sıra numarası gerekli.")
        return cls(count, delay, seed, Fault(fault), at)


@dataclass(frozen=True)
class Simulation:
    """İlk açılışta geçmişi aynı üreteçten beklemeden alır. Yeni oturumlarda bekler."""

    settings: Session
    warmup: int

    @property
    def source_id(self):
        return SyntheticStreamSource(self.settings.seed).source_id

    def stream(self, stop: Event):
        cfg = self.settings
        if not cfg.fault and not self.warmup:
            base = SyntheticStreamSource(cfg.seed, interval=cfg.interval, realtime=True)
            with closing(base.stream(stop)) as samples:
                yield from islice(samples, cfg.count)
            return
        simulator = EnvironmentalSensorSimulator(cfg.seed, interval=cfg.interval)
        samples = simulator.generate(cfg.count)
        initial = min(self.warmup, cfg.count)

        def realtime():
            if initial and (initial == cfg.count or stop.wait(cfg.interval)):
                return
            yield from paced(samples, cfg.interval, wait=stop.wait)

        for sample in chain(islice(samples, initial), realtime()):
            if stop.is_set():
                return
            yield from simulator.apply_fault(sample, cfg.fault if sample.sequence == cfg.fault_at else None)


@contextmanager
def open_source(settings: Session, warmup: int):
    if settings.format == "simulation":
        yield Simulation(settings, warmup)
        return
    # İstemcinin dosya adını veya yerel yolunu kullanma. Mevcut okuyucu biçimi doğrular.
    with TemporaryDirectory(prefix=".dashboard-", dir=ROOT) as folder:
        path = Path(folder) / ("replay." + settings.format)
        path.write_bytes(settings.content.encode("utf-8"))
        yield replay_source(path, RuntimeConfig(interval=settings.interval), realtime=True)


@dataclass
class ObservedSource:
    """Aynı kaydı hem görünüme hem çalışma zamanına iletir, ikinci bir akış oluşturmaz."""

    source: StreamSource
    observe: Callable[[StreamObservation], None]

    @property
    def source_id(self):
        return self.source.source_id

    def stream(self, stop: Event):
        with closing(self.source.stream(stop)) as samples:
            for sample in samples:
                if stop.is_set():
                    return
                if len(sample.sensor_id) > 128 or len(sample.timestamp) > 128:
                    raise ValueError("Sensör kimliği veya zaman damgası 128 karakteri aşıyor.")
                self.observe(sample)
                yield sample
