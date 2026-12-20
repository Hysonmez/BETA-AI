"""6 × 11 sözleşmesi, ham veri koruması ve eğitim kümesinin yalıtımı."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from shutil import copytree
from statistics import fmean, pstdev
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from simulation.engine import EnvironmentalSensorSimulator
from src.application.features import FEATURE_NAMES, INPUT_SHAPE, extract_features
from src.application.preprocessing import Preprocessor, Scale
from training.dataset import build_dataset
from training.preprocessing import CONFIG, fit_training, population_scale
from training.sessions import SPLITS
from training.storage import REPORT, ROOT, load_split, read_index, read_window, split_path


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.processor = Preprocessor.load(ROOT / CONFIG)
        self.records = tuple(EnvironmentalSensorSimulator(seed=100).generate(7))
        self.raw = extract_features(self.records[:6])

    def transform(self, rows):
        return self.processor.transform(rows, feature_names=FEATURE_NAMES)

    def test_published_config_matches_dataset_order_and_counts(self):
        report = json.loads((ROOT / REPORT).read_text(encoding="utf-8"))
        config = self.processor.to_dict()
        self.assertEqual(INPUT_SHAPE, (6, 11))
        self.assertEqual(config["input_shape"], [report["window_length"], len(FEATURE_NAMES)])
        self.assertEqual(config["feature_names"], report["feature_names"])
        self.assertEqual(config["training_dataset_version"], report["version"])
        self.assertEqual(config["training_seed"], report["seed"])
        self.assertEqual(config["training_windows"], report["splits"]["train"]["examples"])
        counts = {name: scale.count for name, scale in self.processor.scales.items()}
        self.assertEqual(counts, {
            "temperature_c": 9280, "temperature_delta_c": 7360,
            "humidity_pct": 9600, "humidity_delta_pct": 8000,
            "pressure_hpa": 9600, "pressure_delta_hpa": 8000,
        })

    def test_wrong_shape_and_missing_row_do_not_trigger_padding(self):
        for size in (0, 5, 7):
            with self.subTest(size=size), self.assertRaises(ValueError):
                self.processor.prepare(self.records[:size])
        for rows in (self.raw[:-1], self.raw * 2, (*self.raw[:-1], self.raw[-1][:-1]),
                     tuple(zip(*self.raw))):
            with self.assertRaises(ValueError):
                self.transform(rows)
        with self.assertRaises(ValueError):
            self.processor.prepare((*self.records[:5], None))

    def test_wrong_type_nonfinite_and_mask_mismatch_are_rejected(self):
        for value in ("3.0", 3, True, None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.transform(((value, *self.raw[0][1:]), *self.raw[1:]))
        for index, value in ((7, float("inf")), (4, float("nan")), (0, 1.0), (3, 0.5),
                             (5, 1.0), (6, 0.1), (8, -2.0), (2, -1.0)):
            rows = [list(row) for row in self.raw]
            rows[0][index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.transform(rows)

    def test_missing_observation_is_a_gap_and_not_a_new_measurement(self):
        records = self.records[:2] + self.records[3:]
        result = self.processor.prepare(records)
        self.assertEqual(len(result), 6)
        self.assertEqual(result[2][:3], (1.0, 2.0, 2.0))
        self.assertEqual(result, self.transform(extract_features(records)))

    def test_numeric_zero_is_scaled_but_placeholders_are_preserved(self):
        records = [
            replace(row, temperature_c=t)
            for row, t in zip(self.records, (0.0, 0.0, "invalid", 1.0, 2.0, 3.0))
        ]
        before = deepcopy(records)
        result = self.processor.prepare(records)
        self.assertEqual(result, self.processor.prepare(records))
        self.assertEqual(records, before)
        temp = self.processor.scales["temperature_c"]
        delta = self.processor.scales["temperature_delta_c"]
        self.assertEqual(result[0][4], -temp.mean / temp.scale)
        self.assertEqual(result[1][6], -delta.mean / delta.scale)
        self.assertEqual(result[2][3:7], (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(result[3][5:7], (0.0, 0.0))
        self.assertEqual([result[0][i] for i in (1, 2, 6, 8, 10)], [0.0] * 5)

    def test_reordered_columns_and_incompatible_config_are_rejected(self):
        with self.assertRaises(ValueError):
            self.processor.transform(self.raw, feature_names=FEATURE_NAMES[::-1])
        edits = [
            (("feature_names",), list(reversed(FEATURE_NAMES))),
            (("input_shape",), [11, 6]),
            (("fit_split",), "validation"),
            (("preprocessing_version",), "2.0.0"),
            (("training_dataset_version",), 2),
            (("training_dataset_version",), True),
            (("transformations", "ddof"), False),
            (("transformations", "zscore", "temperature_c", "mask"), None),
            (("transformations", "zscore", "pressure_hpa", "scale"), 0.0),
            (("transformations", "zscore", "humidity_pct", "mean"), float("inf")),
        ]
        with TemporaryDirectory(dir=ROOT / "tests") as temp:
            path = Path(temp) / "config.json"
            for keys, value in edits:
                config = self.processor.to_dict()
                target = config
                for key in keys[:-1]:
                    target = target[key]
                target[keys[-1]] = value
                path.write_text(json.dumps(config), encoding="utf-8")
                with self.subTest(keys=keys), self.assertRaises(ValueError):
                    Preprocessor.load(path)


class TrainingOnlyTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        partition = patch.dict(SPLITS, train=1, validation=1, test=1)
        partition.start()
        self.addCleanup(partition.stop)
        self.report = build_dataset(self.root, seed=37)

    def test_fit_does_not_need_validation_test_or_their_statistics(self):
        expected = fit_training(self.root)
        isolated = self.root / "isolated"
        copytree(split_path(self.root, "train"), split_path(isolated, "train"))
        self.report["splits"] = {"train": self.report["splits"]["train"]}
        self.report.pop("overlap")
        (isolated / REPORT).parent.mkdir(parents=True)
        (isolated / REPORT).write_text(json.dumps(self.report), encoding="utf-8")
        self.assertEqual(fit_training(isolated), expected)

    def test_held_out_window_copied_into_training_blocks_fit(self):
        train = split_path(self.root, "train")
        path = train / "ornekler" / next(iter(read_index(train)))
        for split in ("validation", "test"):
            other = split_path(self.root, split)
            path.write_bytes((other / "ornekler" / next(iter(read_index(other)))).read_bytes())
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "eğitim oturumuyla"):
                fit_training(self.root)

    def test_statistics_match_only_observed_training_values(self):
        processor = fit_training(self.root)
        raw = [row for x, _ in load_split("train", self.root) for row in x]
        normalized = [
            row for x, _ in load_split("train", self.root, preprocessor=processor) for row in x
        ]
        for i in (0, 1, 2, 3, 5):
            self.assertEqual([r[i] for r in raw], [r[i] for r in normalized])
        for column, mask in ((4, 3), (6, 5), (7, None), (8, 0), (9, None), (10, 0)):
            with self.subTest(column=column):
                selected = [i for i, r in enumerate(raw) if mask is None or r[mask]]
                values = [raw[i][column] for i in selected]
                scaled = [normalized[i][column] for i in selected]
                params = processor.scales[FEATURE_NAMES[column]]
                self.assertEqual(params.count, len(values))
                self.assertAlmostEqual(params.mean, fmean(values), places=12)
                self.assertAlmostEqual(params.scale, pstdev(values), places=12)
                self.assertAlmostEqual(fmean(scaled), 0.0, places=12)
                self.assertAlmostEqual(pstdev(scaled), 1.0, places=12)

    def test_training_loader_and_runtime_with_reloaded_config_agree(self):
        processor = fit_training(self.root)
        path = self.root / "config.json"
        path.write_text(json.dumps(processor.to_dict()), encoding="utf-8")
        runtime = Preprocessor.load(path)
        for split in SPLITS:
            directory = split_path(self.root, split)
            prepared = list(load_split(split, self.root, preprocessor=processor))
            expected = [
                (runtime.prepare(read_window(directory, name)), label)
                for name, label in read_index(directory).items()
            ]
            self.assertEqual(prepared, expected)
        self.assertEqual(processor, fit_training(self.root))

    def test_wrong_dataset_order_blocks_fit(self):
        self.report["feature_names"].reverse()
        (self.root / REPORT).write_text(json.dumps(self.report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "sözleşmesi"):
            fit_training(self.root)

    def test_loader_rejects_preprocessor_from_another_dataset(self):
        processor = fit_training(self.root)
        for foreign in (
            replace(processor, training_seed=38),
            replace(processor, training_windows=processor.training_windows + 1),
        ):
            for split in SPLITS:
                with self.subTest(split=split), self.assertRaisesRegex(ValueError, "farklı"):
                    next(load_split(split, self.root, preprocessor=foreign))


class ScaleTests(unittest.TestCase):
    def test_constant_and_absent_channels_are_distinct(self):
        self.assertEqual(population_scale([0.1] * 3), Scale(0.1, 1.0, 3))
        with self.assertRaises(ValueError):
            population_scale([])
