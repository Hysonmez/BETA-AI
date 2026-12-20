import tempfile
import unittest
from pathlib import Path

from devregoz import usage


class UsageTest(unittest.TestCase):
    def test_reads_memory_and_hottest_zone(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "status").write_text("Name:\tx\nVmRSS:\t  204800 kB\n")
            for i, v in enumerate(("71134", "72741", "bad")):
                (t / f"thermal_zone{i}").mkdir()
                (t / f"thermal_zone{i}" / "temp").write_text(v)
            self.assertEqual(usage.memory_mb(t / "status"), 200.0)
            self.assertEqual(usage.temperature_c(t), 72.7)

    def test_missing_files_give_none_not_zero(self):
        self.assertIsNone(usage.memory_mb(Path("/yok")))
        self.assertIsNone(usage.temperature_c(Path("/yok")))


if __name__ == "__main__":
    unittest.main()
