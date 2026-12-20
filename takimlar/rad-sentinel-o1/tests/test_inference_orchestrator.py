"""Akış hizmetini donanımdan ve ONNX Runtime'dan bağımsız sınar."""

from dataclasses import replace
from datetime import datetime, timedelta
from threading import Event
import unittest
from unittest.mock import Mock

from simulation.engine import EnvironmentalSensorSimulator
from src.application.inference_orchestrator import (
    InferenceOrchestrator, StreamError, StreamStats, softmax,
)
from src.application.window import WindowPrediction
from src.domain import DataOrigin
from src.infrastructure.sources import SyntheticStreamSource


class FiniteSource:
    source_id = "fixture"

    def __init__(self, rows):
        self.rows = rows
        self.closed = False
        self.read = 0

    def stream(self, stop):
        try:
            for row in self.rows:
                self.read += 1
                yield row
        finally:
            self.closed = True


def prediction(window, prepared):
    return WindowPrediction(
        reading=window, value=1.0, class_label="first", logits=(-1000.0, -999.0)
    )


class OrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.source = SyntheticStreamSource(seed=71)
        self.sim = EnvironmentalSensorSimulator(seed=71)
        self.engine = Mock(
            class_labels=("second", "first"), model_version="m", preprocessing_version="p",
            providers=("test",),
        )
        self.engine.predict_prepared.side_effect = prediction
        self.service = InferenceOrchestrator(self.engine)

    def test_empty_short_exact_and_long_streams_are_independent(self):
        for count in (0, 5, 6, 7, 60):
            self.engine.reset_mock()
            source = FiniteSource(self.sim.generate(count) if count else [])
            stats = StreamStats()
            output = list(self.service.run(source, stats=stats))
            windows = max(0, count - 5)
            self.assertEqual([r.window_end_record for r in output], list(range(6, count + 1)))
            self.assertEqual(len({r.prediction_id for r in output}), windows)
            self.assertEqual(self.engine.prepare.call_count, windows)
            self.assertEqual(self.engine.predict_prepared.call_count, windows)
            self.assertEqual(stats, StreamStats(count, windows, windows, 0))
            self.assertTrue(source.closed)

    def test_injected_order_provenance_timings_and_exact_limit(self):
        clock = iter([0] * 5 + [500, 1000, 4000, 6000, 10000])
        service = InferenceOrchestrator(self.engine, clock_ns=lambda: next(clock))
        source = FiniteSource(self.sim.generate(10))
        result, = service.run(source, max_records=6)
        self.assertEqual(source.read, 6)
        self.assertTrue(source.closed)
        window, prepared = self.engine.predict_prepared.call_args.args
        self.assertEqual(window.data_origin, DataOrigin.SIMULATED)
        self.assertIs(prepared, self.engine.prepare.return_value)
        self.engine.prepare.assert_called_once_with(window.observations)
        self.assertEqual(result.window_end_timestamp, window.observations[-1].timestamp)
        self.assertEqual(result.source_id, source.source_id)
        self.assertEqual(result.data_origin, "synthetic")
        self.assertEqual(result.processing_status, "ok")
        self.assertEqual(result.predicted_class, "first")
        self.assertEqual(result.class_id, 1)
        self.assertEqual(list(result.class_scores), ["second", "first"])
        self.assertEqual(result.confidence, result.class_scores["first"])
        self.assertAlmostEqual(result.confidence, 0.7310585786)
        self.assertAlmostEqual(sum(result.class_scores.values()), 1.0)
        self.assertEqual(datetime.fromisoformat(result.timestamp_utc).utcoffset(), timedelta())
        self.assertEqual(result.preprocessing_latency_ms, 0.003)
        self.assertEqual(result.inference_latency_ms, 0.002)
        self.assertEqual(result.end_to_end_latency_ms, 0.0095)

    def test_stop_does_not_advance_or_leak_the_source(self):
        stop = Event()
        source = FiniteSource(self.sim.generate(100))
        results = self.service.run(source, stop=stop)
        self.assertEqual(next(results).window_end_record, 6)
        stop.set()
        self.assertEqual(list(results), [])
        self.assertEqual(source.read, 6)
        self.assertTrue(source.closed)

    def test_feature_or_inference_error_does_not_generate_a_prediction(self):
        for stage, method in (("preprocessing", "prepare"), ("inference", "predict_prepared")):
            with self.subTest(stage=stage):
                bad = Mock()
                getattr(bad, method).side_effect = ValueError("geçersiz girdi")
                stats = StreamStats()
                source = FiniteSource(self.sim.generate(12))
                with self.assertRaises(StreamError) as failure:
                    list(InferenceOrchestrator(bad).run(source, stats=stats))
                self.assertEqual(failure.exception.stage, stage)
                self.assertEqual(stats, StreamStats(6, 1, 0, 1))
                self.assertTrue(source.closed)
                if stage == "preprocessing":
                    bad.predict_prepared.assert_not_called()

    def test_none_record_is_not_end_of_stream(self):
        source = FiniteSource([None, *self.sim.generate(6)])
        with self.assertRaises(StreamError) as failure:
            list(self.service.run(source))
        self.assertEqual(failure.exception.stage, "source")
        self.assertTrue(source.closed)

    def test_mixed_sensor_rejected(self):
        rows = list(self.sim.generate(6))
        rows[3] = replace(rows[3], sensor_id="other")
        with self.assertRaisesRegex(StreamError, "sensör"):
            list(self.service.run(FiniteSource(rows)))
        self.engine.prepare.assert_not_called()

    def test_stable_softmax_and_nonfinite_rejection(self):
        self.assertEqual(softmax((1e30, 1e30, -1e30)), (0.5, 0.5, 0.0))
        for bad in ((), (float("nan"),), (1.0, float("inf")), (-float("inf"), 1.0)):
            with self.assertRaises(ValueError):
                softmax(bad)
