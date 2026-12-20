import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from devregoz import report

REFERENCE = Path(__file__).resolve().parents[3] / "olcum" / "calistir.py"


def official_validator():
    if not REFERENCE.is_file():
        return None
    spec = importlib.util.spec_from_file_location("calistir_ref", REFERENCE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ReportTest(unittest.TestCase):
    def test_rules(self):
        d = report.build("mAP@0.5", 0.5, {"fps": math.nan, "ornek_sayisi": 3},
                         {"a": 1, "b": None, "c": math.inf, "d": True})
        self.assertEqual(d, {"metrik_adi": "mAP@0.5", "metrik_degeri": 0.5, "ornek_sayisi": 3,
                             "ek_metrikler": {"a": 1.0}})
        for name, value in (("", 0.5), ("  ", 0.5), ("m", math.nan), ("m", True), ("m", None)):
            with self.assertRaises(report.ReportError):
                report.build(name, value, {}, {})

    def test_atomic_write_and_official_validator(self):
        """U07/U11: what we write is accepted by the reference sonucu_dogrula."""
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "sonuc.json"
            data = report.build("mAP@0.5", 0.25, {"fps": 12.5, "ornek_sayisi": 10}, {"x": 0.1})
            report.write_atomic(path, data)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), data)
            self.assertEqual(list(Path(t).iterdir()), [path])
            ref = official_validator()
            if ref is None:
                self.skipTest("olcum/calistir.py not found next to takimlar/ (run from the repo root)")
            self.assertEqual(ref.sonucu_dogrula(path)["metrik_degeri"], 0.25)


if __name__ == "__main__":
    unittest.main()
