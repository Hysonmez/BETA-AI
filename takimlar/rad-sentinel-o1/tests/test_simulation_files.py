"""Simülatörün dosya biçimleri ve kayıpsız tekrar oynatma testleri."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
import unittest

from simulation.engine import Sample
from simulation.files import open_writer, read_samples


class SimulationFileTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.sample = Sample(
            sequence=1,
            timestamp="2026-01-01T00:00:00+00:00",
            temperature_c=0.0,
            humidity_pct=48.12,
            pressure_hpa=1013.25,
            device_status="ok",
            source_status="online",
        )

    def test_round_trip_preserves_skips_duplicates_bad_types_and_time_order(self):
        late = replace(
            self.sample,
            sequence=3,
            timestamp="2025-12-31T23:59:59+00:00",
            temperature_c="invalid",
            device_status="low_battery",
            source_status="delayed",
        )
        records = [self.sample, self.sample, late]
        for suffix in (".csv", ".json"):
            with self.subTest(suffix=suffix):
                paths = [self.folder / (name + suffix) for name in ("first", "second")]
                for path in paths:
                    with open_writer(path) as write:
                        for record in records:
                            write(record)
                content = paths[0].read_bytes()
                self.assertEqual(content, paths[1].read_bytes())
                self.assertNotIn(b"\r", content)
                self.assertEqual(content.count(b"synthetic"), len(records))
                self.assertEqual(list(read_samples(paths[0])), records)

    def test_empty_stream_is_replayable(self):
        for suffix in (".csv", ".json"):
            path = self.folder / ("empty" + suffix)
            with open_writer(path):
                pass
            self.assertEqual(list(read_samples(path)), [])

    def test_existing_file_is_not_overwritten(self):
        for suffix in (".csv", ".json"):
            path = self.folder / ("archive" + suffix)
            path.write_bytes(b"protected")
            with self.assertRaises(FileExistsError), open_writer(path):
                self.fail("Mevcut arşiv yazmaya açılmamalı.")
            self.assertEqual(path.read_bytes(), b"protected")

    def test_unsupported_extension_creates_no_file(self):
        path = self.folder / "bad.txt"
        with self.assertRaises(ValueError), open_writer(path):
            self.fail("Desteklenmeyen dosya açılmamalı.")
        self.assertFalse(path.exists())

    def test_json_rejects_unlabelled_ambiguous_or_mistyped_records(self):
        path = self.folder / "malformed.json"
        row = asdict(self.sample)
        without_origin = {key: value for key, value in row.items() if key != "data_origin"}
        for malformed in (
            row,
            [without_origin],
            [dict(row, data_origin="physical")],
            [dict(row, pressure_hpa="1000")],
            [dict(row, extra=True)],
            [None],
        ):
            path.write_text(json.dumps(malformed), encoding="utf-8")
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                list(read_samples(path))
        ambiguous = '[{"data_origin": "physical", ' + json.dumps(row)[1:] + "]"
        path.write_text(ambiguous, encoding="utf-8")
        with self.assertRaises(ValueError):
            list(read_samples(path))

    def test_csv_rejects_unlabelled_and_malformed_rows(self):
        path = self.folder / "malformed.csv"
        with open_writer(path) as write:
            write(self.sample)
        text = path.read_text(encoding="utf-8")
        for malformed in (
            text.replace("data_origin", "other"),
            text.replace("synthetic", "physical"),
            text.replace("1013.25", "invalid"),
            text.rstrip() + ",extra",
            text.rsplit(",", 1)[0],
        ):
            path.write_text(malformed, encoding="utf-8")
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                list(read_samples(path))
