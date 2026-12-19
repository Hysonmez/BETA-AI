"""End-to-end CPU evaluation with a constant-output ONNX model (integration, host only)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from helpers import make_team, make_testset

try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False

SCALE = 640 / 720


@unittest.skipUnless(HAVE_ORT, "onnx/onnxruntime missing (installed in the audit environment)")
class EvaluateTest(unittest.TestCase):
    def run_eval(self, dets, labels, items, mode="cpu", **changes):
        from devregoz import evaluate

        t = Path(self.tmp.name)
        manifest_path = make_team(t / "team", np.asarray(dets, np.float32), np.asarray(labels, np.int64), **changes)
        ts = make_testset(t / "ts", items)
        out = t / "out" / "sonuc.json"
        rc = evaluate.main(["--test-seti", str(ts), "--manifest", str(manifest_path), "--sonuc", str(out),
                            "--mod", mode])
        return rc, out

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_perfect_prediction(self):
        box = np.array([288, 288, 432, 432]) * SCALE
        rc, out = self.run_eval([[*box, 0.9]], [0], [("s03_zybo_0001", ["0 0.5 0.5 0.2 0.2"])])
        self.assertEqual(rc, 0)
        data = json.loads(out.read_text(encoding="utf-8"))
        self.assertAlmostEqual(data["metrik_degeri"], 1.0)
        self.assertEqual(data["ek_metrikler"]["tidl_aktif"], 0.0)
        self.assertEqual(data["ornek_sayisi"], 1)
        line = json.loads((out.parent / "tahminler.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertAlmostEqual(line["dets"][0][0], 288.0, places=3)

    def test_exit_codes(self):
        rc, _ = self.run_eval([[0, 0, 10, 10, 0.9]], [14], [("s03_zybo_0001", ["0 0.5 0.5 0.2 0.2"])])
        self.assertEqual(rc, 3)  # class id 14 violates the output contract
        rc, _ = self.run_eval([[0, 0, 10, 10, 0.9]], [0], [("s03_zybo-uno_0001", ["0 0.5 0.5 0.2 0.2"])])
        self.assertEqual(rc, 4)
        rc, _ = self.run_eval([[0, 0, 10, 10, 0.9]], [0], [("s03_zybo_0001", ["0 0.5 0.5 0.2 0.2"])],
                              mode="tidl")
        self.assertEqual(rc, 3)  # no artifacts / no TIDL provider: never a silent CPU success
        rc, _ = self.run_eval([[0, 0, 10, 10, 0.9]], [0], [("s03_zybo_0001", ["0 0.5 0.5 0.2 0.2"])],
                              test_set__count=2)
        self.assertEqual(rc, 4)


if __name__ == "__main__":
    unittest.main()
