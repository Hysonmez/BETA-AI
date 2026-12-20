"""Kaynak bilgisinin, kayıt sırasının ve mod sınırlarının korunması."""

from datetime import datetime, timezone
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from src.application import ModelInferenceProvider, SensorProvider
from src.domain import DataOrigin, EnvironmentalReading, SensorReading
from src.infrastructure import (
    GemstoneSensorProvider,
    InMemoryMeasurementRepository,
    ReplaySensorProvider,
    SimulatedSensorProvider,
)
from src.interfaces import build_service


class ProviderTests(unittest.TestCase):
    def test_simulation_labels_a_copy_and_keeps_the_subtype(self):
        source = EnvironmentalReading(measurement_type="temperature", value=0.0)
        sensor = SimulatedSensorProvider(lambda: source)
        self.assertIsInstance(sensor, SensorProvider)
        sample = sensor.read()
        self.assertIsInstance(sample, EnvironmentalReading)
        self.assertIs(sample.data_origin, DataOrigin.SIMULATED)
        self.assertEqual(sample.value, 0.0)
        self.assertIsNone(sample.timestamp)
        self.assertIsNone(sample.measurement_uncertainty)
        self.assertIsNone(source.data_origin)

    def test_empty_simulation_produces_no_sample(self):
        self.assertIsNone(SimulatedSensorProvider(lambda: None).read())

    def test_simulation_requires_a_reading(self):
        with self.assertRaises(TypeError):
            SimulatedSensorProvider(lambda: {}).read()

    def test_simulation_does_not_relabel_physical_data(self):
        source = SensorReading(data_origin=DataOrigin.PHYSICAL)
        with self.assertRaises(ValueError):
            SimulatedSensorProvider(lambda: source).read()
        self.assertIs(source.data_origin, DataOrigin.PHYSICAL)

    def test_replay_preserves_order_time_and_unknown_origin(self):
        records = (
            SensorReading(
                timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc), data_origin=DataOrigin.PHYSICAL
            ),
            SensorReading(data_origin=DataOrigin.SIMULATED),
            SensorReading(),
        )
        sensor = ReplaySensorProvider(iter(records))
        for original in records:
            self.assertIs(sensor.read(), original)
        self.assertIsNone(sensor.read())
        self.assertIsNone(sensor.read())

    def test_malformed_replay_item_is_not_end_of_stream(self):
        incomplete = SensorReading(value=None)
        sensor = ReplaySensorProvider([None, incomplete])
        with self.assertRaises(TypeError):
            sensor.read()
        self.assertIs(sensor.read(), incomplete)
        self.assertIsNone(sensor.read())

    def test_memory_store_preserves_duplicates_and_snapshot(self):
        store = InMemoryMeasurementRepository()
        reading = SensorReading(value=0.0)
        store.append(reading)
        snapshot = store.readings
        store.append(reading)
        self.assertEqual(snapshot, (reading,))
        self.assertEqual(store.readings, (reading, reading))


class WiringTests(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryMeasurementRepository()

    def from_profile(self, name, **sources):
        path = Path(__file__).resolve().parents[1] / "configs" / f"{name}.json"
        profile = json.loads(path.read_text(encoding="utf-8"))
        return build_service(**profile, repository=self.store, **sources)

    def test_simulation_and_replay_with_injected_dependencies(self):
        model = Mock(spec_set=ModelInferenceProvider)
        simulated = self.from_profile("simulation", generate=EnvironmentalReading, inference=model)
        sample = simulated.collect_one()
        self.assertIs(sample.data_origin, DataOrigin.SIMULATED)
        self.assertIs(simulated.inference, model)
        replay = self.from_profile("replay", readings=self.store.readings)
        self.assertIs(replay.collect_one(), sample)
        self.assertIsNone(replay.collect_one())
        self.assertEqual(self.store.readings, (sample, sample))
        model.predict.assert_not_called()

    def test_hardware_profile_cannot_report_a_successful_read(self):
        service = self.from_profile("hardware")
        self.assertIsInstance(service.sensor, GemstoneSensorProvider)
        with self.assertRaisesRegex(NotImplementedError, "Gemstone O1"):
            service.collect_one()
        self.assertEqual(self.store.readings, ())

    def test_invalid_or_ambiguous_sources_are_rejected(self):
        generate = Mock()
        for mode, sources in (
            ("unknown", {}),
            ("simulation", {}),
            ("simulation", {"generate": generate, "readings": []}),
            ("replay", {}),
            ("replay", {"generate": generate, "readings": []}),
            ("hardware", {"generate": generate}),
            ("hardware", {"readings": []}),
        ):
            with self.subTest(mode=mode, sources=sources), self.assertRaises(ValueError):
                build_service(mode=mode, repository=self.store, **sources)
        generate.assert_not_called()
