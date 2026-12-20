import tempfile
import unittest
from pathlib import Path

from devregoz import log


class LogTest(unittest.TestCase):
    def test_format_rotation_and_levels(self):
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t) / "a.txt", Path(t) / "b.txt"
            log.setup("INFO", a)
            log.error("evaluate", "model_error", reason="x y")
            log.setup("WARN", b)  # closes a.txt
            log.info("evaluate", "hidden")
            log.warn("evaluate", "shown", n=1)
            log.close()
            line = a.read_text(encoding="utf-8").strip()
            self.assertIn(" ERROR evaluate model_error reason=\"x y\"", line)
            self.assertEqual(b.read_text(encoding="utf-8").count("\n"), 1)
        with self.assertRaises(ValueError):
            log.setup("verbose")


if __name__ == "__main__":
    unittest.main()
