"""Kayıt bütünlüğü girdilerinde veri sızıntısı ve maske denetimleri."""

from dataclasses import asdict, replace
from datetime import datetime, timedelta
from types import SimpleNamespace
import unittest

from simulation.engine import EnvironmentalSensorSimulator, Fault
from src.application.features import FEATURE_NAMES, extract_features


class QualityFeatureTests(unittest.TestCase):
    def setUp(self):
        self.records = tuple(EnvironmentalSensorSimulator(seed=42).generate(6))

    def test_features_ignore_identity_and_absolute_position(self):
        shifted = [
            replace(
                row,
                sensor_id="another-sensor",
                sequence=row.sequence + 200,
                timestamp=(datetime.fromisoformat(row.timestamp) + timedelta(days=5)).isoformat(),
            )
            for row in self.records
        ]
        expected = extract_features(self.records)
        self.assertEqual(expected, extract_features(shifted))
        self.assertEqual(len(expected), len(self.records))
        for row in expected:
            self.assertEqual(len(row), len(FEATURE_NAMES))
            self.assertTrue(all(type(value) is float for value in row))

    def test_file_names_session_metadata_and_targets_never_enter_features(self):
        annotated = [
            SimpleNamespace(
                **asdict(row), filename="duplicate_record.csv", label="duplicate_record",
                class_id=2, session_id="test-session", seed=999,
            )
            for row in self.records
        ]
        self.assertEqual(extract_features(annotated), extract_features(self.records))

    def test_order_gaps_repetitions_and_negative_time_are_preserved(self):
        first, second, third, *_ = self.records
        rows = extract_features([first, third, third, replace(third, timestamp=second.timestamp)])
        self.assertEqual([row[:3] for row in rows], [
            (0.0, 0.0, 0.0),
            (1.0, 2.0, 2.0),
            (1.0, 0.0, 0.0),
            (1.0, 0.0, -1.0),
        ])
        self.assertEqual(extract_features([third])[0][:3], (0.0, 0.0, 0.0))

    def test_mask_distinguishes_zero_from_non_numeric_temperature(self):
        records = [
            replace(row, temperature_c=temp)
            for row, temp in zip(self.records, (0.0, 0.0, "invalid", 1.0, 1.5))
        ]
        rows = extract_features(records)
        self.assertEqual([row[3:7] for row in rows], [
            (1.0, 0.0, 0.0, 0.0),
            (1.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 0.0),
            (1.0, 1.0, 0.0, 0.0),
            (1.0, 1.5, 1.0, 0.5),
        ])
        self.assertEqual(records[2].temperature_c, "invalid")

    def test_fractional_seconds_and_deltas_use_observed_values(self):
        first = replace(
            self.records[0], timestamp="2026-01-01T00:00:00Z",
            humidity_pct=45.0, pressure_hpa=1012.5,
        )
        second = replace(
            self.records[1], timestamp="2026-01-01T03:00:00.125+03:00",
            humidity_pct=46.5, pressure_hpa=1012.0,
        )
        a, b = extract_features([first, second])
        self.assertEqual(b[2], 0.125)
        self.assertEqual(a[7:], (45.0, 0.0, 1012.5, 0.0))
        self.assertEqual(b[7:], (46.5, 1.5, 1012.0, -0.5))

    def test_column_order_and_hand_calculated_rows(self):
        self.assertEqual(FEATURE_NAMES, (
            "has_previous", "sequence_delta", "elapsed_seconds",
            "temperature_numeric", "temperature_c", "temperature_delta_available",
            "temperature_delta_c", "humidity_pct", "humidity_delta_pct",
            "pressure_hpa", "pressure_delta_hpa",
        ))
        first = replace(
            self.records[0], sequence=11, timestamp="2026-02-01T08:00:00Z",
            temperature_c=20.5, humidity_pct=50.0, pressure_hpa=995.5,
        )
        second = replace(
            first, sequence=13, timestamp="2026-02-01T08:00:01.500Z",
            temperature_c=19.0, humidity_pct=50.25, pressure_hpa=996.0,
        )
        self.assertEqual(extract_features([first, second]), (
            (0.0, 0.0, 0.0, 1.0, 20.5, 0.0, 0.0, 50.0, 0.0, 995.5, 0.0),
            (1.0, 2.0, 1.5, 1.0, 19.0, 1.0, -1.5, 50.25, 0.25, 996.0, 0.5),
        ))

    def test_repeated_extraction_reads_only_five_observation_fields(self):
        allowed = {"sequence", "timestamp", "temperature_c", "humidity_pct", "pressure_hpa"}
        accessed = set()

        class WatchedRow(SimpleNamespace):
            def __getattribute__(self, name):
                if name != "__class__":
                    if name not in allowed:
                        raise AssertionError(f"İzin verilmeyen alan okundu: {name}")
                    accessed.add(name)
                return super().__getattribute__(name)

        expected = extract_features(self.records)
        for fault in Fault:
            rows = [
                WatchedRow(
                    **asdict(record), fault=fault, scenario_id=fault.value,
                    label="valid_record", generator_code="synthetic_v1",
                )
                for record in self.records
            ]
            for _ in range(2):
                accessed.clear()
                self.assertEqual(extract_features(rows), expected)
                self.assertEqual(accessed, allowed)

    def test_invalid_raw_values_raise_explicit_errors(self):
        invalid_values = (
            ("sequence", True), ("timestamp", 42), ("humidity_pct", "45.0"),
            ("pressure_hpa", None), ("temperature_c", False),
            ("temperature_c", float("nan")), ("humidity_pct", float("inf")),
            ("pressure_hpa", float("-inf")),
        )
        for field, value in invalid_values:
            record = SimpleNamespace(**(asdict(self.records[0]) | {field: value}))
            with self.subTest(field=field, value=value), self.assertRaises((TypeError, ValueError)):
                extract_features([record])
        with self.assertRaises((TypeError, ValueError)):
            extract_features([None])

    def test_missing_and_text_temperatures_mask_both_neighboring_deltas(self):
        for value in (None, "19.5", "invalid"):
            middle = SimpleNamespace(**(asdict(self.records[1]) | {"temperature_c": value}))
            with self.subTest(value=value):
                rows = extract_features([self.records[0], middle, self.records[2]])
                self.assertEqual(rows[1][3:7], (0.0, 0.0, 0.0, 0.0))
                self.assertEqual(rows[2][5:7], (0.0, 0.0))
