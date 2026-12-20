"""Tek oturumda ısınma ve zamanlı sentetik akış. Eğitim paketi gerektirmez."""

from dataclasses import asdict
import platform
from time import perf_counter_ns
from typing import TYPE_CHECKING

import numpy as np
import onnxruntime as ort

from src.application.inference_orchestrator import InferenceOrchestrator, StreamStats
from src.infrastructure.sources import SyntheticStreamSource

from .config import RuntimeConfig
from .runner import model_info

if TYPE_CHECKING:
    from src.infrastructure.inference.onnx_engine import OnnxEngine


def _summary(times: list[float]) -> dict:
    median, p95, p99 = np.percentile(times, [50, 95, 99])
    return dict(mean=float(np.mean(times)), median=float(median), p95=float(p95), p99=float(p99))


def benchmark(engine: "OnnxEngine", config: RuntimeConfig, seed: int, warmup: int) -> dict:
    count = config.max_records if config.max_records is not None else 1000
    if count < config.window_size or warmup < 1:
        raise ValueError("Ölçüm en az bir tam pencere ve bir ısınma çağrısı gerektirir.")
    service = InferenceOrchestrator(engine, stride=config.stride)
    interval = config.interval or 1.0
    warmup_records = config.window_size + (warmup - 1) * config.stride
    warmup_source = SyntheticStreamSource(seed=seed + 1, interval=interval)
    warmed = sum(1 for _ in service.run(warmup_source, max_records=warmup_records))
    if warmed != warmup:
        raise RuntimeError("Isınma çağrıları tamamlanamadı.")

    source = SyntheticStreamSource(seed=seed, interval=interval)
    stats = StreamStats()
    inference, preprocessing, end_to_end = [], [], []
    start = perf_counter_ns()
    for result in service.run(source, max_records=count, stats=stats):
        inference.append(result.inference_latency_ms)
        preprocessing.append(result.preprocessing_latency_ms)
        end_to_end.append(result.end_to_end_latency_ms)
    seconds = (perf_counter_ns() - start) / 1e9
    expected = 1 + (count - config.window_size) // config.stride
    if stats.records_processed != count or stats.successful_inferences != expected:
        raise RuntimeError("Ölçüm beklenen kayıt ve pencere sayısına ulaşmadı.")
    return {
        **model_info(engine),
        "environment": {
            "platform": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "python": platform.python_version(),
            "onnxruntime": ort.__version__, "numpy": np.__version__,
            **({"intra_op_threads": 1, "inter_op_threads": 1} if not engine.experimental else {}),
        },
        "data_origin": "synthetic", "source_id": source.source_id, "seed": seed,
        "interval_seconds": interval, "window_size": config.window_size, "stride": config.stride,
        "warmup_calls_excluded": warmed, **asdict(stats),
        "inference_latency_ms": _summary(inference),
        "preprocessing_latency_ms": _summary(preprocessing),
        "end_to_end_latency_ms": _summary(end_to_end),
        "total_seconds": seconds, "windows_per_second": stats.successful_inferences / seconds,
        "scope": {
            "inference": "predict_prepared, tensör denetimleri ve sınıf seçimi dahil",
            "end_to_end": "Son gözlemin alınmasından sonuç alanlarının hesaplanmasına kadar",
            "total": "Sentetik üretim, pencereler, tahminler ve sürelerin toplanması",
            "excluded": ["model yükleme", "ısınma", "dosya okuma", "bekleme", "çıktı", "özet"],
        },
    }
