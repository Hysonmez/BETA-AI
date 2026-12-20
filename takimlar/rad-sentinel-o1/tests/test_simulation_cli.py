"""Simülatörün dosyadan ve komut satırından uçtan uca doğrulanması."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from simulation import EnvironmentalSensorSimulator, Fault
from simulation.cli import main
from simulation.files import read_samples
from simulation.stream import environmental_readings, paced
from src.domain import DataOrigin
from src.infrastructure import InMemoryMeasurementRepository
from src.interfaces import build_service


class SimulationCLITests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def run_cli(self, *args):
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()):
            self.assertEqual(main(list(args)), 0)
        return [json.loads(row) for row in out.getvalue().splitlines()]

    def generate(self, name, *args):
        folder = self.root / name
        self.run_cli("generate", "--output-dir", str(folder), "--seed", "42", "--count", "8", *args)
        return folder

    def test_both_formats_are_reproducible_and_replay_without_repairs(self):
        faults = (
            "--fault", "missing:2", "--fault", "duplicate:3",
            "--fault", "wrong_type:4", "--fault", "timestamp:6",
        )
        a = self.generate("a", *faults)
        b = self.generate("b", *faults)
        clean = self.generate("clean")
        for path in a.iterdir():
            self.assertEqual(path.read_bytes(), (b / path.name).read_bytes())
        manifest = json.loads((a / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["data_origin"], "synthetic")
        self.assertEqual(manifest["faults"]["2"], "missing")
        original = self.run_cli("replay", str(a / "original.csv"))
        self.assertEqual(original, self.run_cli("replay", str(clean / "simulated.json")))
        changed = self.run_cli("replay", str(a / "simulated.json"))
        self.assertEqual(changed, self.run_cli("replay", str(a / "simulated.csv")))
        self.assertEqual([s["sequence"] for s in changed], [1, 3, 3, 4, 5, 6, 7, 8])
        self.assertEqual(changed[1], changed[2])
        self.assertEqual(changed[3]["temperature_c"], "invalid")
        self.assertLess(changed[5]["timestamp"], changed[4]["timestamp"])
        self.assertTrue(all(s["data_origin"] == "synthetic" for s in original + changed))

    def test_rate_override_and_stored_interval_change_only_the_pacing(self):
        def instant(samples, interval):
            return samples

        with patch("simulation.cli.paced", side_effect=instant) as pacing:
            folder = self.root / "live"
            live = self.run_cli(
                "generate", "--output-dir", str(folder), "--seed", "1", "--count", "4",
                "--format", "csv", "--realtime", "--interval", "0.25", "--fault", "missing:3",
            )
            self.assertEqual(pacing.call_args.args[1], 0.25)
            self.assertFalse((folder / "simulated.json").exists())
            file = str(folder / "simulated.csv")
            self.assertEqual(self.run_cli("replay", file, "--realtime"), live)
            self.assertEqual(pacing.call_args.args[1], 0.25)
            self.assertEqual(self.run_cli("replay", file, "--realtime", "--interval", "2"), live)
            self.assertEqual(pacing.call_args.args[1], 2)

    def test_invalid_scenario_fails_before_writing(self):
        for args in (
            ("--fault", "missing:0"), ("--fault", "duplicate:9"),
            ("--fault", "unknown:1"), ("--fault", "missing:1", "--fault", "timestamp:1"),
            ("--interval", "0"), ("--interval", "nan"), ("--start", "2026-01-01T00:00:00"),
        ):
            with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                self.generate("bad", *args)
            self.assertEqual(error.exception.code, 2)
            self.assertFalse((self.root / "bad").exists())

    def test_previous_run_is_never_overwritten(self):
        folder = self.generate("existing", "--format", "json")
        initial = {path.name: path.read_bytes() for path in folder.iterdir()}
        with self.assertRaises(SystemExit):
            self.generate("existing", "--format", "csv")
        self.assertEqual(initial, {path.name: path.read_bytes() for path in folder.iterdir()})

    def test_provider_integration_preserves_units_and_provenance(self):
        folder = self.generate("provider", "--format", "json")
        records = read_samples(folder / "original.json")
        readings = environmental_readings(records)
        store = InMemoryMeasurementRepository()
        service = build_service(mode="simulation", generate=lambda: next(readings, None), repository=store)
        for _ in range(3):
            service.collect_one()
        self.assertEqual([r.unit for r in store.readings], ["°C", "%", "hPa"])
        self.assertTrue(all(r.data_origin is DataOrigin.SIMULATED for r in store.readings))
        self.assertTrue(all(r.measurement_uncertainty is None for r in store.readings))
        self.assertEqual(len({r.timestamp for r in store.readings}), 1)


class StreamTests(unittest.TestCase):
    def test_pacing_uses_sequence_and_compensates_for_elapsed_work(self):
        simulator = EnvironmentalSensorSimulator(seed=42)
        first, _, third, fourth = simulator.generate(4)
        shifted, = simulator.apply_fault(fourth, Fault.TIMESTAMP)
        stream = [first, third, third, shifted]
        times = iter([10.0, 10.25, 12.0, 12.125])
        waits = []
        replay = list(paced(stream, 1.0, clock=lambda: next(times), wait=waits.append))
        self.assertEqual(replay, stream)
        self.assertEqual(waits, [1.75, 0.875])

    def test_wrong_type_cannot_enter_a_numeric_reading(self):
        simulator = EnvironmentalSensorSimulator(seed=1)
        original = next(simulator.generate(1))
        changed = simulator.apply_fault(original, Fault.WRONG_TYPE)
        with self.assertRaises(ValueError):
            next(environmental_readings(changed))
        self.assertEqual(asdict(changed[0])["temperature_c"], "invalid")
