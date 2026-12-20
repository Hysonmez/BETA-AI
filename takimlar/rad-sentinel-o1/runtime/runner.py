"""Modeli bir kez kurar ve seçilen çevrimdışı kaynağı uygulama servisine bağlar."""

from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from src.application.inference_orchestrator import (
    ClassificationResult, InferenceOrchestrator, StreamError, StreamSource, StreamStats,
)
from src.infrastructure.inference.contract import INPUT_SIZE, OUTPUT_SIZE, TIDL_PROVIDER
from src.infrastructure.inference.platform_info import detect_platform
from src.infrastructure.sources import CSVReplaySource, JSONReplaySource, SyntheticStreamSource

from .config import RuntimeConfig

if TYPE_CHECKING:
    from src.infrastructure.inference.onnx_engine import OnnxEngine


def load_engine(config: RuntimeConfig) -> "OnnxEngine":
    # Eksik çalışma zamanı da CLI'da yapılandırılmış bir hata verir.
    import onnxruntime as ort
    from src.infrastructure.inference.onnx_engine import OnnxEngine

    paths = dict(model_path=config.model_path, metadata_path=config.metadata_path,
                 preprocessing_path=config.preprocessing_path)
    if config.execution_provider == TIDL_PROVIDER:
        from src.infrastructure.inference.tidl_engine import TidlEngine

        return TidlEngine(**paths, artifacts_path=config.artifacts_path)
    available = tuple(ort.get_available_providers())
    if config.execution_provider not in available:
        raise RuntimeError(f"{config.execution_provider} kullanılamıyor. Sağlayıcılar {available}.")
    return OnnxEngine(**paths)


def model_info(engine: "OnnxEngine") -> dict:
    return {
        "status": "ok", "model_version": engine.model_version,
        "sha256": engine.model_sha256, "preprocessing_version": engine.preprocessing_version,
        "execution_provider": engine.providers[0], "class_labels": engine.class_labels,
        "requested_provider": engine.requested_provider, "session_providers": engine.providers,
        "experimental": engine.experimental, "platform": detect_platform(),
        "timed_tidl_subgraphs": getattr(engine, "timed_subgraphs", None),
        "input_shape": INPUT_SIZE, "output_shape": OUTPUT_SIZE, "dtype": "float32",
    }


def health(engine: "OnnxEngine", config: RuntimeConfig) -> dict:
    """Kurucu dosyaları, özetleri ve gerçek tensörleri doğruladıktan sonra çalışır."""
    source = SyntheticStreamSource(seed=42)
    stream = InferenceOrchestrator(engine).run(source, max_records=config.window_size)
    with closing(stream):
        result = next(stream, None)
    if result is None:
        raise StreamError("health", "Sentetik deneme penceresi üretilemedi.")
    return {
        **model_info(engine), "data_origin": result.data_origin,
        "inference_latency_ms": result.inference_latency_ms,
        "preprocessing_latency_ms": result.preprocessing_latency_ms,
        "end_to_end_latency_ms": result.end_to_end_latency_ms,
        "predicted_class": result.predicted_class, "logits": result.logits,
        "checks": {
            "model_file": True, "sha256": True, "preprocessing": True,
            "tensor_contract": True, "onnxruntime": True, "execution_provider": True,
            "synthetic_smoke": True, "finite_logits": True,
        },
    }


def replay_source(path: Path, config: RuntimeConfig, realtime: bool) -> StreamSource:
    if config.interval is not None and not realtime:
        raise ValueError("Oynatma aralığı için --realtime seçin.")
    suffix = path.suffix.lower()
    if suffix not in (".csv", ".json"):
        raise ValueError("Oynatma girdisi CSV veya JSON olmalı.")
    source = CSVReplaySource if suffix == ".csv" else JSONReplaySource
    return source(path, interval=config.interval, realtime=realtime)


def run_stream(
    engine: "OnnxEngine", source: StreamSource, config: RuntimeConfig,
    emit: Callable[[ClassificationResult], None], stop: Event,
) -> StreamStats:
    stats = StreamStats()
    service = InferenceOrchestrator(engine, stride=config.stride)
    results = service.run(source, stop=stop, max_records=config.max_records, stats=stats)
    with closing(results):
        for result in results:
            emit(result)
    return stats
