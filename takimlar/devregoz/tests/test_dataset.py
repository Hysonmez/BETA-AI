import tempfile
import unittest
from pathlib import Path

from helpers import make_testset

from devregoz import dataset

POS = ["0 0.5 0.5 0.2 0.2"]


class DatasetTest(unittest.TestCase):
    def build(self, items, **kw):
        self.tmp = tempfile.TemporaryDirectory()
        return make_testset(Path(self.tmp.name) / "ts", items, **kw)

    def tearDown(self):
        if hasattr(self, "tmp"):
            self.tmp.cleanup()

    def test_valid_set_and_subsets(self):
        root = self.build([("s03_uno_0001", POS), ("s03_zybo_0001", POS), ("s03_yok_0001", [])])
        s = dataset.load(root, expected_count=3)
        self.assertEqual([x.subset for x in s], ["uno", "negatif", "zybo"])
        self.assertAlmostEqual(s[0].gt[0, 1], 288.0)

    def test_rejects(self):
        cases = {
            "combined board": [("s03_zybo-uno_0001", POS)],
            "bad name": [("s03_zybo_1", POS)],
            "empty positive": [("s03_zybo_0001", [])],
            "boxes on yok": [("s03_yok_0001", POS)],
            "fractional class": [("s03_zybo_0001", ["0.5 0.5 0.5 0.2 0.2"])],
            "class range": [("s03_zybo_0001", ["14 0.5 0.5 0.2 0.2"])],
            "outside": [("s03_zybo_0001", ["0 0.95 0.5 0.2 0.2"])],
            "nan": [("s03_zybo_0001", ["0 nan 0.5 0.2 0.2"])],
            "only negatives": [("s03_yok_0001", [])],
        }
        for name, items in cases.items():
            with self.subTest(name), self.assertRaises(dataset.DatasetError):
                dataset.load(self.build(items))

    def test_wrong_size_count_and_missing_files(self):
        with self.assertRaises(dataset.DatasetError):
            dataset.load(self.build([("s03_zybo_0001", POS)], side=640))
        with self.assertRaises(dataset.DatasetError):
            dataset.load(self.build([("s03_zybo_0001", POS)]), expected_count=2)
        root = self.build([("s03_zybo_0001", POS)])
        (root / "siniflar.txt").unlink()
        with self.assertRaises(dataset.DatasetError):
            dataset.load(root)
        root = self.build([("s03_zybo_0001", POS)])
        (root / "etiketler" / "s03_zybo_0002.txt").write_text("", encoding="utf-8")
        with self.assertRaises(dataset.DatasetError):
            dataset.load(root)
        root = self.build([("s03_zybo_0001", POS)])
        (root / "goruntuler" / "s03_zybo_0002.jpg").write_bytes(b"not a jpeg")
        with self.assertRaises(dataset.DatasetError):
            dataset.load(root)

    def test_train_names_allow_combined(self):
        self.assertEqual(dataset.parse_name("s01b_zybo-nucleo_0004", dataset.TRAIN_NAME)[1], ("zybo", "nucleo"))


if __name__ == "__main__":
    unittest.main()
