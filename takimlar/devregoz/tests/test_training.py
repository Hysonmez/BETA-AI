"""Data-preparation tools: leakage, naming, calibration list and threshold sync (U03/U10)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from helpers import make_testset

TEAM = Path(__file__).resolve().parents[1]
TRAINING = TEAM / "training"
POS = ["0 0.5 0.5 0.2 0.2", "1 0.2 0.2 0.1 0.1", "2 0.8 0.8 0.1 0.1", "3 0.2 0.8 0.1 0.1",
       "4 0.8 0.2 0.1 0.1", "5 0.5 0.2 0.1 0.1", "6 0.5 0.8 0.1 0.1", "7 0.2 0.5 0.1 0.1", "8 0.8 0.5 0.1 0.1",
       "9 0.35 0.2 0.1 0.1", "10 0.35 0.8 0.1 0.1", "11 0.65 0.2 0.1 0.1", "12 0.65 0.8 0.1 0.1", "13 0.35 0.5 0.1 0.1"]


def run(script, *args):
    return subprocess.run([sys.executable, str(TRAINING / script), *map(str, args)],
                          capture_output=True, text=True)


def distinct_set(root: Path, items):
    """Like make_testset but every image gets different content (avoids near-duplicate hits)."""
    import cv2

    make_testset(root, items)
    rng = np.random.default_rng(abs(hash(root.name)) % 2**32)
    for p in sorted((root / "goruntuler").glob("*.jpg")):
        cv2.imwrite(str(p), rng.integers(0, 256, (720, 720, 3), dtype=np.uint8))
    return root


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_good_split_and_coco_ids(self):
        tr = distinct_set(self.t / "tr", [("s01b_zybo_0001", POS), ("s01b_yok_0001", [])])
        va = distinct_set(self.t / "va", [("s02_nucleo_0001", POS)])
        r = run("split.py", "--egitim", tr, "--dogrulama", va, "--cikti", self.t / "coco")
        self.assertEqual(r.returncode, 0, r.stderr)
        coco = json.loads((self.t / "coco/annotations/instances_train.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted({a["category_id"] for a in coco["annotations"]}), list(range(1, 15)))
        self.assertEqual([c["name"] for c in coco["categories"]][0], "entegre")
        r = run("split.py", "--egitim", tr, "--dogrulama", va, "--cikti", self.t / "coco")
        self.assertNotEqual(r.returncode, 0)  # never overwrite

    def test_smoke_dev_split(self):
        tr = distinct_set(self.t / "tr", [("s01a_zybo_0001", POS), ("s01a_nucleo_0001", POS), ("s01a_o1_0001", POS)])
        r = run("split.py", "--egitim", tr, "--duman-dev", "1", "--cikti", self.t / "smoke")
        self.assertEqual(r.returncode, 0, r.stderr)
        summary = json.loads((self.t / "smoke/ozet.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["duman"])
        self.assertEqual((summary["train"]["images"], summary["val"]["images"]), (2, 1))
        r = run("split.py", "--egitim", tr, "--duman-dev", "3", "--cikti", self.t / "smoke2")
        self.assertNotEqual(r.returncode, 0)

    def test_leakage_is_rejected(self):
        tr = distinct_set(self.t / "tr", [("s01b_zybo_0001", POS)])
        cases = {
            "s03 in val": [("s03_zybo_0001", POS)],
        }
        for i, (name, items) in enumerate(cases.items()):
            va = distinct_set(self.t / f"va{i}", items)
            r = run("split.py", "--egitim", tr, "--dogrulama", va, "--cikti", self.t / f"o{i}")
            self.assertNotEqual(r.returncode, 0, name)
        same = self.t / "same"
        make_testset(same, [("s02_zybo_0001", POS)])
        (same / "goruntuler" / "s02_zybo_0001.jpg").write_bytes((tr / "goruntuler" / "s01b_zybo_0001.jpg").read_bytes())
        r = run("split.py", "--egitim", tr, "--dogrulama", same, "--cikti", self.t / "o_same")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("aynı içerik", r.stderr)


class TestsetTest(unittest.TestCase):
    def test_build_and_leak(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            tr = distinct_set(t / "tr", [("s01b_zybo_0001", POS), ("s01b_nucleo_0001", POS)])
            va = distinct_set(t / "va", [("s02_o1_0001", POS)])
            self.assertEqual(run("split.py", "--egitim", tr, "--dogrulama", va, "--cikti", t / "coco").returncode, 0)
            s3 = distinct_set(t / "s3", [("s03_uno_0001", POS), ("s03_yok_0001", [])])
            r = run("make_testset.py", "--girdi", s3, "--cikti", t / "test", "--egitim-veri", t / "coco")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("test_set.count=2", r.stdout)
            leak = t / "leak"
            make_testset(leak, [("s03_zybo_0001", POS)])
            src = tr / "goruntuler" / "s01b_zybo_0001.jpg"
            (leak / "goruntuler" / "s03_zybo_0001.jpg").write_bytes(src.read_bytes())
            r = run("make_testset.py", "--girdi", leak, "--cikti", t / "test2", "--egitim-veri", t / "coco")
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse((t / "test2").exists())
            empty = t / "empty"
            make_testset(empty, [])
            r = run("make_testset.py", "--girdi", empty, "--cikti", t / "test3", "--egitim-veri", t / "coco")
            self.assertNotEqual(r.returncode, 0)


class CalibTest(unittest.TestCase):
    def test_needs_enough_frames(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            items = [(f"s01b_{b}_{i:04d}", POS) for b in ("zybo", "nucleo", "o1", "uno") for i in range(1, 6)]
            items += [(f"s01b_yok_{i:04d}", []) for i in range(1, 3)]
            tr = distinct_set(t / "tr", items)
            va = distinct_set(t / "va", [("s02_o1_0001", POS)])
            self.assertEqual(run("split.py", "--egitim", tr, "--dogrulama", va, "--cikti", t / "coco").returncode, 0)
            r = run("calib_list.py", "--coco", t / "coco", "--cikti", t / "calib.txt")
            self.assertEqual(r.returncode, 0, r.stderr)
            lines = (t / "calib.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 20)
            self.assertEqual(len({x.split()[0] for x in lines}), 20)
            (t / "coco/train/s01b_yok_0002.jpg").unlink()
            self.assertNotEqual(run("calib_list.py", "--coco", t / "coco", "--cikti", t / "c2.txt").returncode, 0)
            src = t / "coco/train/s01b_yok_0001.jpg"
            (t / "coco/train/s01a_yok_2001.jpg").write_bytes(src.read_bytes() + b"\0")
            r = run("calib_list.py", "--coco", t / "coco", "--cikti", t / "c3.txt", "--ek", "s01a_*_2*.jpg")
            self.assertEqual(r.returncode, 0, r.stderr)
            last = (t / "c3.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual((len(last), sum("s01a_" in x for x in last)), (20, 1))


class PrototxtTest(unittest.TestCase):
    TI = ("detection_output_param { num_classes: 9 nms_param { nms_threshold: 0.45 top_k: 200 }\n"
          " code_type: CODE_TYPE_YOLO_X keep_top_k: 200 confidence_threshold: 0.3 }\n")

    def test_sync_with_manifest(self):
        sys.path.insert(0, str(TRAINING))
        import prototxt

        th = json.loads((TEAM / "model/manifest.json").read_text(encoding="utf-8"))["thresholds"]
        self.assertEqual(prototxt.read(self.TI)["confidence_threshold"], 0.3)
        fixed = prototxt.apply(self.TI, th)
        self.assertEqual(prototxt.read(fixed), {"confidence_threshold": 0.01, "nms_threshold": 0.45,
                                                "top_k": 200.0, "keep_top_k": 200.0})
        self.assertIn("num_classes: 9", fixed)


if __name__ == "__main__":
    unittest.main()
