"""Ölçümlerin, sonuçların ve cihaz bilgilerinin korunmasını denetler."""

from dataclasses import FrozenInstanceError, asdict
from datetime import datetime, timezone
import unittest

from src.domain import (
    DataOrigin,
    DataQualityResult,
    DeviceStatus,
    EnvironmentalReading,
    PredictionResult,
    SensorReading,
)


class ReadingTests(unittest.TestCase):
    def test_missing_fields_remain_unknown(self):
        for reading_type in (SensorReading, EnvironmentalReading):
            with self.subTest(reading_type=reading_type):
                reading = reading_type()
                self.assertTrue(all(value is None for value in asdict(reading).values()))

    def test_environmental_reading_keeps_all_metadata_including_zeroes(self):
        metadata = {
            "timestamp": datetime(2026, 1, 1, tzinfo=timezone.utc),
            "sensor_id": "sim-temp",
            "measurement_type": "temperature",
            "value": 0.0,
            "unit": "°C",
            "data_origin": DataOrigin.SIMULATED,
            "calibration_status": "unknown",
            "measurement_uncertainty": 0.0,
        }
        reading = EnvironmentalReading(**metadata)
        self.assertIsInstance(reading, SensorReading)
        self.assertEqual(asdict(reading), metadata)
        with self.assertRaises(FrozenInstanceError):
            reading.unit = "K"

    def test_physical_reading_cannot_be_relabelled_or_overwritten(self):
        reading = SensorReading(data_origin=DataOrigin.PHYSICAL, value=0.0)
        with self.assertRaises(FrozenInstanceError):
            reading.data_origin = DataOrigin.SIMULATED
        with self.assertRaises(FrozenInstanceError):
            reading.value = None


class ResultTests(unittest.TestCase):
    def test_quality_findings_leave_incomplete_reading_intact(self):
        reading = SensorReading(data_origin=DataOrigin.PHYSICAL)
        quality = DataQualityResult(reading, issues=("missing_unit",))
        self.assertIs(quality.reading, reading)
        self.assertIsNone(quality.score)
        self.assertIsNone(reading.unit)
        with self.assertRaises(FrozenInstanceError):
            quality.issues = ()

    def test_prediction_does_not_inherit_measurement_uncertainty(self):
        reading = SensorReading(data_origin=DataOrigin.SIMULATED, measurement_uncertainty=0.1)
        prediction = PredictionResult(reading)
        self.assertIs(prediction.reading, reading)
        self.assertIsNone(prediction.uncertainty)
        self.assertIsNone(prediction.model_id)
        self.assertIsNone(prediction.value)
        with self.assertRaises(FrozenInstanceError):
            prediction.uncertainty = reading.measurement_uncertainty


class DeviceStatusTests(unittest.TestCase):
    def test_unknown_status_is_distinct_from_disconnected(self):
        unknown = DeviceStatus()
        self.assertIsNone(unknown.connected)
        self.assertIsNone(unknown.timestamp)
        disconnected = DeviceStatus(connected=False)
        self.assertIs(disconnected.connected, False)
        with self.assertRaises(FrozenInstanceError):
            disconnected.connected = True
