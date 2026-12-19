"""Static contract of the team folder (C01 complements): entry scripts, LF, tracked layout."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TEAM = Path(__file__).resolve().parents[1]


class ContractTest(unittest.TestCase):
    def test_entry_scripts(self):
        text = (TEAM / "degerlendir.sh").read_text(encoding="utf-8")
        self.assertIn("exec python3 -m devregoz.evaluate", text)
        self.assertIn("--mod tidl", text)
        self.assertIn('"$CIKTI_DIZINI/sonuc.json"', text)
        self.assertIn("devregoz.verify", (TEAM / "kurulum.sh").read_text(encoding="utf-8"))
        for f in ("degerlendir.sh", "kurulum.sh", "scripts/check", "scripts/demo.sh", "scripts/kart_ortam.sh",
                  "scripts/model_sums.sh"):
            raw = (TEAM / f).read_bytes()
            self.assertNotIn(b"\r", raw, f)
            self.assertTrue(raw.startswith(b"#!/usr/bin/env bash"), f)

    def test_requirements_pinned_or_empty(self):
        for line in (TEAM / "requirements.txt").read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                self.assertIn("==", line)

    def test_classes_file(self):
        from devregoz.manifest import CLASSES

        names = (TEAM / "test-seti/siniflar.txt").read_text(encoding="utf-8").split()
        self.assertEqual(names, CLASSES)

    def test_training_config_and_colors_match_classes(self):
        import re

        from devregoz.demo import COLORS
        from devregoz.manifest import CLASSES

        text = (TEAM / "training/devregoz_tiny_lite.py").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"'(\w+)'", re.search(r"^classes = \((.*?)\)", text, re.M | re.S)[1]), CLASSES)
        self.assertIn(f"num_classes={len(CLASSES)}", text)
        self.assertEqual(len(set(COLORS)), len(CLASSES))

    def test_kurulum_fails_without_model(self):
        """Finding 1: a team folder without real model files must not pass setup."""
        with tempfile.TemporaryDirectory() as t:
            dst = Path(t) / "team"
            subprocess.run(["cp", "-r", str(TEAM), str(dst)], check=True)
            for p in (dst / "model").glob("model.onnx"):
                p.unlink()
            env = {**os.environ, "PYTHONPATH": ""}
            r = subprocess.run(["bash", str(dst / "kurulum.sh")], capture_output=True, text=True, env=env)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("HATA", r.stderr)

    def test_evaluate_usage_exit_code(self):
        r = subprocess.run([sys.executable, "-m", "devregoz.evaluate", "--bogus"], capture_output=True,
                           env={**os.environ, "PYTHONPATH": str(TEAM / "src")})
        self.assertEqual(r.returncode, 2)


if __name__ == "__main__":
    unittest.main()
