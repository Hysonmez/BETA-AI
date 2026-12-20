"""Donanım ve model gerektirmeyen sürekli akış ve tekrar oynatma testleri."""

from contextlib import closing
from dataclasses import asdict
from io import StringIO
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from simulation.engine import EnvironmentalSensorSimulator, Fault
from simulation.files import open_writer
from simulation.stream import paced
from src.infrastructure.sources import CSVReplaySource, JSONReplaySource, SyntheticStreamSource


def _fixed_clock(samples, interval, *, wait):
    return paced(samples, interval, wait=wait, clock=lambda: 0.0)


class SourceTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.csv = root / "simulated.csv"
        self.json = root / "simulated.json"
        self.manifest = root / "manifest.json"

    def test_synthetic_matches_simulator_across_stream_restarts(self):
        source = SyntheticStreamSource(seed=42, interval=0.125)
        expected = list(EnvironmentalSensorSimulator(seed=42, interval=0.125).generate(1024))
        self.assertEqual(source.source_id, "synthetic:seed=42")
        for _ in range(2):
            stop = Event()
            stream = source.stream(stop)
            with patch.object(stop, "wait") as wait:
                self.assertEqual(list(islice(stream, 1024)), expected)
                self.assertEqual(next(stream).sequence, 1025)
                stop.set()
                self.assertIsNone(next(stream, None))
                wait.assert_not_called()
        with closing(SyntheticStreamSource(seed=43).stream(Event())) as other:
            self.assertNotEqual(next(other), expected[0])

    def test_stop_before_first_read_skips_even_missing_files(self):
        stop = Event()
        stop.set()
        sources = (SyntheticStreamSource(42), CSVReplaySource(self.csv), JSONReplaySource(self.json))
        for source in sources:
            self.assertEqual(list(source.stream(stop)), [])

    def test_replay_preserves_faults_origin_and_order_without_writing(self):
        sim = EnvironmentalSensorSimulator(seed=2)
        a, _, c, d, e = sim.generate(5)
        records = [
            a, c, c, *sim.apply_fault(d, Fault.WRONG_TYPE), *sim.apply_fault(e, Fault.TIMESTAMP)
        ]
        for source in (CSVReplaySource(self.csv), JSONReplaySource(self.json)):
            with self.subTest(source=source.source_id):
                with open_writer(source.path) as write:
                    for record in records:
                        write(record)
                original = source.path.read_bytes()
                for _ in range(2):
                    stop = Event()
                    with patch.object(stop, "wait") as wait:
                        replay = list(source.stream(stop))
                        wait.assert_not_called()
                    self.assertEqual(replay, records)
                    self.assertEqual([r.sequence for r in replay], [1, 3, 3, 4, 5])
                    self.assertEqual({r.data_origin for r in replay}, {"synthetic"})
                self.assertEqual(source.path.read_bytes(), original)

    @patch("src.infrastructure.sources.paced", new=_fixed_clock)
    def test_realtime_wait_can_be_interrupted_before_next_delivery(self):
        for path in (self.csv, self.json):
            with open_writer(path) as write:
                for sample in EnvironmentalSensorSimulator(seed=9).generate(2):
                    write(sample)

        def check_interruption(source, expected_delay):
            stop = Event()
            stream = source.stream(stop)
            with patch.object(stop, "wait", side_effect=lambda delay: stop.set()) as wait:
                self.assertEqual(next(stream).sequence, 1)
                wait.assert_not_called()
                self.assertIsNone(next(stream, None))
                wait.assert_called_once_with(expected_delay)

        check_interruption(CSVReplaySource(self.csv, realtime=True), 1.0)
        self.manifest.write_text(
            '{"data_origin":"synthetic","interval_seconds":0.125}', encoding="utf-8"
        )
        check_interruption(CSVReplaySource(self.csv, realtime=True), 0.125)
        check_interruption(JSONReplaySource(self.json, realtime=True), 0.125)
        check_interruption(JSONReplaySource(self.json, interval=0.5, realtime=True), 0.5)
        check_interruption(SyntheticStreamSource(9, interval=2.0, realtime=True), 2.0)

    def test_empty_archives_end_without_synthetic_fallback(self):
        for source in (CSVReplaySource(self.csv), JSONReplaySource(self.json)):
            with open_writer(source.path):
                pass
            self.assertEqual(list(source.stream(Event())), [])

    def test_invalid_csv_json_and_non_synthetic_origin_are_rejected(self):
        sample = next(EnvironmentalSensorSimulator(seed=1).generate(1))
        row = json.dumps(asdict(sample))
        for text in ("", "[", "[{}]", f"[{row}", f"[{row},]", f"[{row}] null", f"[{row}{row}]"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.json.write_text(text, encoding="utf-8")
                list(JSONReplaySource(self.json).stream(Event()))
        self.csv.write_text("wrong,header\n1,2\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            list(CSVReplaySource(self.csv).stream(Event()))

        for path, source_type in ((self.csv, CSVReplaySource), (self.json, JSONReplaySource)):
            archive = path.with_name("input" + path.suffix)
            with open_writer(archive) as write:
                write(sample)
            invalid = archive.read_text(encoding="utf-8").replace("synthetic", "physical")
            path.write_text(invalid, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "synthetic"):
                list(source_type(path).stream(Event()))
            self.assertEqual(path.read_text(encoding="utf-8"), invalid)

    def test_json_is_incremental_even_with_multiline_and_split_objects(self):
        records = list(EnvironmentalSensorSimulator(seed=13).generate(160))
        rows = [asdict(record) for record in records]
        rows[0]["sensor_id"] = "ç" * 9000
        text = json.dumps(rows, indent=2, ensure_ascii=False)
        file = StringIO(text)
        with patch.object(Path, "open", return_value=file):
            stream = JSONReplaySource(self.json).stream(Event())
            self.assertEqual(next(stream).sensor_id, rows[0]["sensor_id"])
            self.assertLess(file.tell(), len(text))
            stream.close()
            self.assertTrue(file.closed)
        self.json.write_text(text, encoding="utf-8")
        replay = list(JSONReplaySource(self.json).stream(Event()))
        self.assertEqual(replay[1:], records[1:])
