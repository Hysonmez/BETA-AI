"""Portların ve uygulama servisinin donanımsız birim testleri."""

import unittest
from unittest.mock import create_autospec

from src.application import (
    MeasurementRepository,
    MeasurementService,
    ModelInferenceProvider,
    SensorProvider,
)
from src.domain import DataOrigin, PredictionResult, SensorReading


class PortTests(unittest.TestCase):
    def test_ports_require_implementations(self):
        for port in (SensorProvider, ModelInferenceProvider, MeasurementRepository):
            with self.subTest(port=port), self.assertRaises(TypeError):
                port()


class MeasurementServiceTests(unittest.TestCase):
    def setUp(self):
        self.sensor = create_autospec(SensorProvider, instance=True, spec_set=True)
        self.store = create_autospec(MeasurementRepository, instance=True, spec_set=True)
        self.model = create_autospec(ModelInferenceProvider, instance=True, spec_set=True)
        self.service = MeasurementService(
            sensor=self.sensor, repository=self.store, inference=self.model
        )

    def test_incomplete_measurement_is_preserved_without_inference(self):
        reading = SensorReading(data_origin=DataOrigin.PHYSICAL, value=None)
        self.sensor.read.return_value = reading
        self.assertIs(self.service.collect_one(), reading)
        self.sensor.read.assert_called_once_with()
        self.store.append.assert_called_once_with(reading)
        self.assertIs(self.store.append.call_args.args[0], reading)
        self.model.predict.assert_not_called()

    def test_no_reading_is_not_an_empty_record(self):
        self.sensor.read.return_value = None
        self.assertIsNone(self.service.collect_one())
        self.store.append.assert_not_called()

    def test_read_failure_is_not_silently_replaced(self):
        self.sensor.read.side_effect = OSError("sensor")
        with self.assertRaises(OSError):
            self.service.collect_one()
        self.store.append.assert_not_called()

    def test_write_failure_is_reported_without_retrying(self):
        self.sensor.read.return_value = SensorReading()
        self.store.append.side_effect = OSError("storage")
        with self.assertRaises(OSError):
            self.service.collect_one()
        self.store.append.assert_called_once()

    def test_prediction_uses_injected_port_without_another_read(self):
        reading = SensorReading(data_origin=DataOrigin.SIMULATED)
        expected = PredictionResult(reading)
        self.model.predict.return_value = expected
        self.assertIs(self.service.predict(reading), expected)
        self.model.predict.assert_called_once_with(reading)
        self.sensor.read.assert_not_called()
        self.store.append.assert_not_called()

    def test_prediction_cannot_be_attached_to_an_equal_but_distinct_record(self):
        self.model.predict.return_value = PredictionResult(SensorReading())
        with self.assertRaises(ValueError):
            self.service.predict(SensorReading())

    def test_missing_inference_provider_is_explicit(self):
        service = MeasurementService(sensor=self.sensor, repository=self.store)
        with self.assertRaises(RuntimeError):
            service.predict(SensorReading())
