"""Makine çıktısı ve kullanıcıya yönelik tek satırlık sonuçlar."""

from dataclasses import asdict
import json
from typing import TextIO

from ...application.inference_orchestrator import ClassificationResult


def write_jsonl(payload: dict, stream: TextIO) -> None:
    line = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    print(line, file=stream, flush=True)


def write_prediction(result: ClassificationResult, output_format: str, stream: TextIO) -> None:
    if output_format == "jsonl":
        write_jsonl(asdict(result), stream)
        return
    print(
        f"{result.timestamp_utc} | {result.source_id} | kayıt {result.window_end_record} | "
        f"{result.predicted_class} | softmax {result.confidence:.6f} | "
        f"çıkarım {result.inference_latency_ms:.4f} ms | "
        f"{result.execution_provider} | {result.data_origin}",
        file=stream, flush=True,
    )


def write_report(report: dict, output_format: str, stream: TextIO) -> None:
    if output_format == "jsonl":
        write_jsonl(report, stream)
        return
    for name, value in report.items():
        if isinstance(value, (dict, tuple, list)):
            value = json.dumps(value, ensure_ascii=False, allow_nan=False)
        print(f"{name} = {value}", file=stream)
