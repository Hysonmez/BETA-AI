"""Yapılandırılmış ve insan tarafından okunabilir çıktı sözleşmeleri."""

from dataclasses import replace
from io import StringIO
import json
import unittest

from src.application.inference_orchestrator import ClassificationResult
from src.infrastructure.output import write_prediction


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.result = ClassificationResult(
            prediction_id="fixture", timestamp_utc="2026-02-01T00:00:00+00:00",
            model_version="m", preprocessing_version="p", predicted_class="b", class_id=1,
            logits=(2.0, 3.0), confidence=0.731, class_scores={"a": 0.269, "b": 0.731},
            window_size=6, window_end_record=6, window_end_timestamp="2026-01-01T00:00:05Z",
            execution_provider="test", inference_latency_ms=0.2,
            preprocessing_latency_ms=0.3, end_to_end_latency_ms=0.6,
            data_origin="synthetic", source_id="test-source",
        )

    def test_jsonl_roundtrip_and_no_line_injection(self):
        stream = StringIO()
        source_id = 'birinci\nikinci "ç"'
        for i in range(2):
            result = replace(self.result, prediction_id=str(i), source_id=source_id)
            write_prediction(result, "jsonl", stream)
        lines = stream.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        for i, line in enumerate(lines):
            data = json.loads(line, parse_constant=self.fail)
            self.assertEqual(data["prediction_id"], str(i))
            self.assertEqual(data["source_id"], source_id)
            self.assertEqual(data["class_scores"]["b"], data["confidence"])
            self.assertEqual(data["logits"], [2, 3])

    def test_nonfinite_output_does_not_leave_partial_json(self):
        stream = StringIO()
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                write_prediction(replace(self.result, confidence=value), "jsonl", stream)
        self.assertEqual(stream.getvalue(), "")

    def test_console_identifies_softmax_and_origin(self):
        stream = StringIO()
        write_prediction(self.result, "console", stream)
        line = stream.getvalue()
        self.assertEqual(len(line.splitlines()), 1)
        for field in (self.result.timestamp_utc, " | b | ", "softmax 0.731", "0.2000 ms", "test", "synthetic"):
            self.assertIn(field, line)
