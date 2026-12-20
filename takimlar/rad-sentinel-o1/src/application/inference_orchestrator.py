"""Sıralı çevre gözlemlerini tek bir enjekte edilmiş modelle sınıflandırır."""

from collections.abc import Callable, Generator, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from math import exp, fsum, isfinite
from threading import Event
from time import perf_counter_ns
from typing import Generic, Protocol, TypeVar
from uuid import uuid4

from ..domain import DataOrigin
from .features import Observation
from .window import EnvironmentalWindow, SlidingWindow, WindowPrediction


class StreamObservation(Observation, Protocol):
    @property
    def data_origin(self) -> str: ...

    @property
    def sensor_id(self) -> str: ...


class StreamSource(Protocol):
    @property
    def source_id(self) -> str: ...

    def stream(self, stop: Event) -> Generator[StreamObservation, None, None]: ...


Prepared = TypeVar("Prepared")


class WindowEngine(Protocol[Prepared]):
    """Hazırlanan tensörün türünü model sağlayıcısı belirler."""

    class_labels: tuple[str, ...]
    model_version: str
    preprocessing_version: str

    @property
    def providers(self) -> tuple[str, ...]: ...

    def prepare(self, records: Sequence[Observation]) -> Prepared: ...

    def predict_prepared(self, reading: EnvironmentalWindow, x: Prepared) -> WindowPrediction: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ClassificationResult:
    prediction_id: str
    timestamp_utc: str
    model_version: str
    preprocessing_version: str
    predicted_class: str
    class_id: int
    confidence: float
    class_scores: dict[str, float]
    logits: tuple[float, ...]
    window_size: int
    window_end_record: int
    window_end_timestamp: str
    execution_provider: str
    inference_latency_ms: float
    preprocessing_latency_ms: float
    end_to_end_latency_ms: float
    data_origin: str
    source_id: str
    processing_status: str = "ok"


@dataclass(slots=True)
class StreamStats:
    records_processed: int = 0
    windows_created: int = 0
    successful_inferences: int = 0
    failed_operations: int = 0


class StreamError(RuntimeError):
    def __init__(self, stage: str, message: str):
        self.stage = stage
        self.stats: StreamStats | None = None
        super().__init__(message)


def softmax(logits: tuple[float, ...]) -> tuple[float, ...]:
    """En büyük logiti çıkararak taşmayı önler. Kalibrasyon uygulamaz."""
    if not logits or not all(map(isfinite, logits)):
        raise ValueError("Logitler sonlu ve dolu olmalı.")
    peak = max(logits)
    weights = tuple(exp(x - peak) for x in logits)
    total = fsum(weights)
    return tuple(w / total for w in weights)


class InferenceOrchestrator(Generic[Prepared]):
    def __init__(
        self, engine: WindowEngine[Prepared], *, stride: int = 1,
        clock_ns: Callable[[], int] = perf_counter_ns,
    ) -> None:
        self.engine = engine
        self.stride = stride
        self._clock = clock_ns

    def run(
        self, source: StreamSource, *, stop: Event | None = None,
        max_records: int | None = None, stats: StreamStats | None = None,
    ) -> Generator[ClassificationResult, None, None]:
        """Her çağrı yeni bir akıştır. Önceki pencere başka kaynağa taşınmaz."""
        if max_records is not None and (type(max_records) is not int or max_records < 1):
            raise ValueError("Kayıt sınırı pozitif tam sayı olmalı.")
        stop = stop if stop is not None else Event()
        stats = stats if stats is not None else StreamStats()
        window = SlidingWindow(stride=self.stride, origin=DataOrigin.SIMULATED)
        sensor_id = None
        try:
            with closing(source.stream(stop)) as samples:
                received = 0
                while not stop.is_set() and (max_records is None or received < max_records):
                    try:
                        sample = next(samples)
                    except StopIteration:
                        break
                    if stop.is_set():
                        break
                    started = self._clock()
                    if sample is None:
                        raise ValueError("Kaynak boş bir gözlem yayımladı.")
                    received += 1
                    stats.records_processed += 1
                    if sample.data_origin != "synthetic":
                        raise ValueError("Bu akış yalnızca synthetic kayıtları destekler.")
                    if sensor_id is not None and sample.sensor_id != sensor_id:
                        raise ValueError("Aynı akışta farklı sensörler birleştirilemez.")
                    sensor_id = sample.sensor_id
                    reading = window.push(sample)
                    if reading is None:
                        continue
                    stats.windows_created += 1
                    result = self._predict(reading, source.source_id, sample, received, started)
                    stats.successful_inferences += 1
                    yield result
        except Exception as error:
            stats.failed_operations += 1
            if isinstance(error, StreamError):
                error.stats = stats
                raise
            failure = StreamError("source", str(error))
            failure.stats = stats
            raise failure from error

    def _predict(
        self, reading: EnvironmentalWindow, source_id: str, sample: StreamObservation,
        record_number: int, started: int,
    ) -> ClassificationResult:
        stage = "preprocessing"
        try:
            before = self._clock()
            x = self.engine.prepare(reading.observations)
            prepared = self._clock()
            stage = "inference"
            prediction = self.engine.predict_prepared(reading, x)
            inferred = self._clock()
            stage = "classification"
            labels = self.engine.class_labels
            logits = prediction.logits
            if prediction.reading is not reading or len(logits) != len(labels):
                raise ValueError("Pencere veya sınıf sayısı uyuşmuyor.")
            scores = dict(zip(labels, softmax(logits)))
            index = max(range(len(logits)), key=logits.__getitem__)
            if prediction.value != index or prediction.class_label != labels[index]:
                raise ValueError("Sınıf kararı model skorlarıyla uyuşmuyor.")
            return ClassificationResult(
                prediction_id=str(uuid4()),
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                model_version=self.engine.model_version,
                preprocessing_version=self.engine.preprocessing_version,
                predicted_class=labels[index], class_id=index,
                confidence=scores[labels[index]], class_scores=scores, logits=logits,
                window_size=len(reading.observations),
                window_end_record=record_number,
                window_end_timestamp=sample.timestamp,
                execution_provider=self.engine.providers[0],
                inference_latency_ms=(inferred - prepared) / 1e6,
                preprocessing_latency_ms=(prepared - before) / 1e6,
                data_origin=sample.data_origin, source_id=source_id,
                end_to_end_latency_ms=(self._clock() - started) / 1e6,
            )
        except Exception as error:
            raise StreamError(stage, str(error)) from error
