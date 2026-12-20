"""Model, eğitim paketi veya sensör gerektirmeyen altyapı denetimleri."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "degerlendir.sh"


def find_bash():
    # Windows'un System32/bash.exe yönlendiricisi Windows yollarını yorumlamaz.
    if os.name == "nt" and (git := shutil.which("git")):
        git_bash = Path(git).parent.parent / "bin" / "bash.exe"
        if git_bash.is_file():
            return str(git_bash)
    return shutil.which("bash") or "bash"


BASH = find_bash()


class ProjectTests(unittest.TestCase):
    def test_profiles_are_explicit(self):
        for mode in ("simulation", "replay", "hardware"):
            with self.subTest(mode=mode):
                path = ROOT / "configs" / f"{mode}.json"
                self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["mode"], mode)

    def test_dependencies_are_separate(self):
        def packages(filename):
            lines = (ROOT / filename).read_text(encoding="utf-8").splitlines()
            names = set()
            for line in lines:
                entry = line.partition("#")[0].strip()
                if entry:
                    self.assertRegex(entry, r"^[\w.-]+==[^\s;]+(?:\s*;.+)?$")
                    names.add(entry.partition("==")[0].lower())
            return names

        runtime = packages("requirements.txt")
        training = packages("requirements-training.txt")
        dev = packages("requirements-dev.txt")
        self.assertIn("onnxruntime", runtime)
        self.assertIn("pytest", dev)
        self.assertTrue({"torch", "onnx"} <= training)
        self.assertFalse({"pytest", "torch", "onnx"} & runtime)
        self.assertNotIn("torch", dev)

    def test_result_schema(self):
        schema = json.loads((ROOT / "docs/sonuc.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(set(schema["required"]), {"metrik_adi", "metrik_degeri"})
        fields = schema["properties"]
        self.assertEqual(fields["metrik_degeri"]["type"], "number")
        self.assertEqual(fields["ek_metrikler"]["additionalProperties"], {"type": "number"})
        for key in ("fps", "gecikme_ort_ms", "gecikme_p95_ms", "ornek_sayisi"):
            self.assertIn("number", fields[key]["type"])


class EvaluationScriptTests(unittest.TestCase):
    def test_script_format(self):
        content = SCRIPT.read_bytes()
        self.assertTrue(content.startswith(b"#!/usr/bin/env bash\n"))
        self.assertNotIn(b"\r", content)
        subprocess.run([BASH, "-n", SCRIPT.name], check=True, cwd=ROOT)

    def test_missing_context(self):
        env = os.environ.copy()
        for key in ("TAKIM_DIZINI", "TEST_SETI", "CIKTI_DIZINI"):
            env.pop(key, None)
        result = subprocess.run(
            [BASH, SCRIPT.name], cwd=ROOT, env=env, capture_output=True, timeout=10
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"TAKIM_DIZINI", result.stderr)

    def test_no_result_without_evaluation(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests", prefix="test alanı ") as tmp:
            work = Path(tmp)
            (work / "test-seti").mkdir()
            output = work / "cikti"
            output.mkdir()
            env = dict(os.environ, TAKIM_DIZINI=".", TEST_SETI="test-seti", CIKTI_DIZINI="cikti")
            result = subprocess.run(
                [BASH, SCRIPT.as_posix()], cwd=work, env=env, capture_output=True, timeout=10
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(b"RAD-SENTINEL O1", result.stderr)
            self.assertEqual(list(output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
