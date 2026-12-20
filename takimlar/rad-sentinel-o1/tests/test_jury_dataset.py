"""Yalnızca bağımsız ve geçici sentetik pencerelerle okuyucu sözleşmesini sınar."""

from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from simulation.engine import EnvironmentalSensorSimulator, Fault
from simulation.files import open_writer
from src.infrastructure.quality_dataset import read_index, read_window


class QualityDatasetTests(unittest.TestCase):
    labels = ("clean_fixture", "fault_fixture")
    first = "ornek_95217.csv"
    second = "ornek_82015.csv"
    header = "dosya_adi,sinif_no\n"

    def setUp(self):
        folder = TemporaryDirectory(prefix="jury fixture ", dir=Path(__file__).resolve().parent)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.samples = self.root / "ornekler"
        self.samples.mkdir()
        self.classes = self.root / "siniflar.txt"
        self.index = self.root / "etiketler.csv"
        self.classes.write_text("\n".join(self.labels) + "\n", encoding="utf-8")
        self.write_targets(f"{self.first},1\n{self.second},0\n")

        simulator = EnvironmentalSensorSimulator(seed=90734013)
        a, _, c, d, e, f = simulator.generate(6)
        self.changed = (
            a, c, c, *simulator.apply_fault(d, Fault.WRONG_TYPE),
            *simulator.apply_fault(e, Fault.TIMESTAMP), f,
        )
        self.clean = tuple(EnvironmentalSensorSimulator(seed=90734014).generate(6))
        self.write_records(self.first, self.changed)
        self.write_records(self.second, self.clean)

    def write_records(self, name, records):
        with open_writer(self.samples / name) as write:
            for record in records:
                write(record)

    def write_targets(self, body):
        self.index.write_text(self.header + body, encoding="utf-8")

    def test_index_order_independent_windows_and_unmodified_samples(self):
        original = (self.samples / self.first).read_bytes()
        targets = read_index(self.root, self.labels)
        self.assertEqual(list(targets.items()), [(self.first, 1), (self.second, 0)])
        records = read_window(self.root, self.first)
        self.assertEqual(records, self.changed)
        self.assertEqual([r.sequence for r in records], [1, 3, 3, 4, 5, 6])
        self.assertEqual(records[3].temperature_c, "invalid")
        self.assertLess(records[4].timestamp, records[3].timestamp)
        self.assertEqual(read_window(self.root, self.second), self.clean)
        self.assertEqual((self.samples / self.first).read_bytes(), original)

    def test_reference_label_cannot_affect_window(self):
        self.write_targets(f"{self.first},0\n{self.second},1\n")
        self.assertEqual(read_index(self.root, self.labels)[self.first], 0)
        self.assertEqual(read_window(self.root, self.first), self.changed)

    def test_model_order_and_label_uniqueness_are_required(self):
        with self.assertRaisesRegex(ValueError, "sınıf sırası"):
            read_index(self.root, self.labels[::-1])
        for labels in ((), ("", "b"), ("same", "same"), ("a\nb", "c")):
            self.classes.write_text("\n".join(labels) + "\n", encoding="utf-8")
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                read_index(self.root, labels)

    def test_malformed_or_duplicate_index_rows_are_rejected(self):
        malformed = (
            "", "sinif_no,dosya_adi\n", self.header, self.header + '"unclosed',
            self.header + f"{self.first}\n", self.header + f"{self.first},0,extra\n",
            self.header + f"{self.first},1\n{self.second},0\n{self.first},0\n",
        )
        for text in malformed:
            self.index.write_text(text, encoding="utf-8")
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_index(self.root, self.labels)

    def test_class_ids_follow_supplied_metadata_only(self):
        for target in ("2", "5", "-1", "00", "1.0", " 0", "", "fault_fixture"):
            self.write_targets(f"{self.first},{target}\n{self.second},0\n")
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "sınıf numarası"):
                read_index(self.root, self.labels)

    def test_unlabelled_and_missing_files_are_rejected(self):
        pair = f"{self.first},1\n{self.second},0\n"
        for body in (f"{self.first},1\n", pair + "ornek_99999.csv,0\n"):
            self.write_targets(body)
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, "bire bir"):
                read_index(self.root, self.labels)
        with self.assertRaises(ValueError):
            read_window(self.root, "ornek_99999.csv")

    def test_unsafe_names_are_rejected_in_both_entry_points(self):
        for name in (
            "../" + self.first, "..\\" + self.first, "/tmp/" + self.first,
            "ornek_1.csv", "ornek_12345.csv.bak", "ornek_12345.csv:other", "a.csv",
        ):
            self.write_targets(f"{name},1\n{self.second},0\n")
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "örnek adı"):
                    read_index(self.root, self.labels)
                with self.assertRaisesRegex(ValueError, "örnek adı"):
                    read_window(self.root, name)

    def test_links_in_dataset_are_rejected_without_following_them(self):
        # Windows'ta bağlantı oluşturma iznine ihtiyaç duymadan lstat sonucunu sınar.
        lstat = Path.lstat
        sample = self.samples / self.first
        for link in (self.root, self.samples, self.index, self.classes, sample):
            def inspect(path):
                return SimpleNamespace(st_mode=stat.S_IFLNK) if path == link else lstat(path)

            with self.subTest(link=link), patch.object(Path, "lstat", inspect):
                with self.assertRaisesRegex(ValueError, "bağlantı"):
                    read_index(self.root, self.labels)
                if link in (self.root, self.samples, sample):
                    with self.assertRaisesRegex(ValueError, "bağlantı"):
                        read_window(self.root, self.first)

    def test_blank_row_is_not_silently_skipped(self):
        path = self.samples / self.first
        original = path.read_text(encoding="utf-8")
        path.write_text(original.replace("\n", "\n\n", 1), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "CSV satırı 2"):
            read_window(self.root, self.first)

    def test_short_and_long_files_are_never_padded_or_truncated(self):
        for size in (0, 5, 7):
            name = f"ornek_{size:05d}.csv"
            self.write_records(name, (self.clean[0],) * size)
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "6 gözlem"):
                read_window(self.root, name)
