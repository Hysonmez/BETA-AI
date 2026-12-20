"""Sentetik küme üretimi, etiket tutarlılığı ve sızıntı denetimlerinin testleri."""

from collections import Counter
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.application.features import FEATURE_NAMES
from training.dataset import build_dataset
from training.integrity import Identities, check_separation, observed_label, verify_dataset
from training.sessions import (
    DEFAULT_SEED, LABELS, SPLITS, STRIDE, WINDOW, WINDOWS_PER_SESSION, sessions, windows,
)
from training.storage import LOCAL, ROOT, load_split, read_index, read_window, split_path


class SessionTests(unittest.TestCase):
    def test_partition_precedes_windowing_and_is_reproducible(self):
        plan = list(sessions(DEFAULT_SEED))
        self.assertEqual(plan, list(sessions(DEFAULT_SEED)))
        self.assertEqual(Counter(session.split for session in plan), SPLITS)
        self.assertEqual(len({s.start for s in plan}), len(plan))
        seeds = {s.seed for s in plan}
        self.assertEqual(len(seeds), len(plan))
        self.assertTrue(seeds.isdisjoint(s.seed for s in sessions(DEFAULT_SEED + 1)))

    def test_non_overlapping_windows_and_observable_labels(self):
        session = next(sessions(DEFAULT_SEED))
        raw = tuple(session.simulator().generate(STRIDE * WINDOWS_PER_SESSION))
        used = set()
        counts = Counter()
        for _, target, rows in windows(session, raw):
            self.assertEqual(len(rows), WINDOW)
            self.assertEqual(observed_label(rows), LABELS[target])
            self.assertTrue(all(r.data_origin == "synthetic" for r in rows))
            positions = {row.sequence for row in rows}
            self.assertTrue(used.isdisjoint(positions))
            used.update(positions)
            counts[target] += 1
        self.assertEqual(counts, dict.fromkeys(range(5), 10))

    def test_leak_detection_ignores_name_timestamp_and_sensor_id(self):
        first = next(next(sessions(5)).simulator().generate(1))
        copy = replace(first, sequence=999, sensor_id="other", timestamp="2030-01-01T00:00:00Z")
        for a, b in combinations(SPLITS, 2):
            groups = {a: Identities(), b: Identities()}
            groups[a].add_record(first)
            groups[b].add_record(copy)
            with self.subTest(pair=(a, b)), self.assertRaisesRegex(ValueError, "measurements"):
                check_separation(groups)

    def test_reused_session_seed_or_model_input_fails(self):
        for key in ("sessions", "seeds", "inputs"):
            left, right = Identities(), Identities()
            getattr(left, key).add(1)
            getattr(right, key).add(1)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_separation({"train": left, "test": right})

    def test_jury_windows_match_held_out_sessions(self):
        # Gerçek jüri dizini nihai değerlendirmeye kadar açılmaz.
        fixture = TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(fixture.cleanup)
        seed = DEFAULT_SEED + 1
        with patch.dict(SPLITS, train=1, validation=1, test=4):
            build_dataset(Path(fixture.name), seed=seed)
            plan = list(sessions(seed))
        directory = split_path(Path(fixture.name), "test")
        targets = read_index(directory)
        self.assertEqual(Counter(targets.values()), dict.fromkeys(range(5), 40))
        for session in plan:
            if session.split != "test":
                continue
            raw = tuple(session.simulator().generate(STRIDE * WINDOWS_PER_SESSION))
            for name, target, expected in windows(session, raw):
                self.assertEqual(targets.pop(name), target)
                window = read_window(directory, name)
                self.assertEqual(window, expected)
                self.assertEqual(observed_label(window), LABELS[target])
        self.assertFalse(targets)


class DiskIntegrityTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        small = patch.dict(SPLITS, train=1, validation=1, test=1)
        small.start()
        self.addCleanup(small.stop)
        self.report = build_dataset(self.root)

    def test_fresh_build_and_independent_loaders(self):
        self.assertEqual(verify_dataset(self.root), self.report)
        self.assertEqual(build_dataset(self.root), self.report)
        inputs = {}
        for split in SPLITS:
            pairs = list(load_split(split, self.root))
            self.assertEqual(Counter(y for _, y in pairs), dict.fromkeys(range(5), 10))
            inputs[split] = {x for x, _ in pairs}
            self.assertEqual(len(inputs[split]), WINDOWS_PER_SESSION)
            for x, _ in pairs:
                self.assertEqual(len(x), WINDOW)
                self.assertTrue(all(len(step) == len(FEATURE_NAMES) for step in x))
        for a, b in combinations(inputs, 2):
            self.assertTrue(inputs[a].isdisjoint(inputs[b]))

    def test_train_example_copied_over_test_with_same_label_is_detected(self):
        train = split_path(self.root, "train")
        test = split_path(self.root, "test")
        src = next(name for name, label in read_index(train).items() if label == 0)
        dest = next(name for name, label in read_index(test).items() if label == 0)
        (test / "ornekler" / dest).write_bytes((train / "ornekler" / src).read_bytes())
        with self.assertRaisesRegex(ValueError, "özgün oturum"):
            verify_dataset(self.root)

    def test_changed_label_does_not_change_features_and_fails_verification(self):
        directory = split_path(self.root, "train")
        before = next(load_split("train", self.root))
        path = directory / "etiketler.csv"
        lines = path.read_text(encoding="utf-8").splitlines()
        name, label = lines[1].split(",")
        lines[1] = f"{name},{(int(label) + 1) % len(LABELS)}"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        after = next(load_split("train", self.root))
        self.assertEqual(before[0], after[0])
        self.assertNotEqual(before[1], after[1])
        with self.assertRaisesRegex(ValueError, "hatalı etikete"):
            verify_dataset(self.root)

    def test_orphaned_sample_is_rejected(self):
        folder = split_path(self.root, "validation") / "ornekler"
        (folder / "unlabelled.csv").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "bire bir"):
            verify_dataset(self.root)

    def test_unplanned_source_copy_is_rejected(self):
        originals = self.root / LOCAL / "originals"
        path = next((originals / "train").glob("*.csv"))
        (originals / "test" / path.name).write_bytes(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "Özgün oturum dosyaları"):
            verify_dataset(self.root)
