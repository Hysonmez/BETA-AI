"""Gerçek Bash betiği, takım kopyası ve geçici sentetik etiketlerle uçtan uca sınama."""

import csv
from hashlib import sha256
from importlib.util import find_spec
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from .jury_fixture import ROOT, make_fixture, official_result, run_script


HAS_RUNTIME = find_spec("numpy") is not None and find_spec("onnxruntime") is not None


def _hashes(folder):
    return {p.name: sha256(p.read_bytes()).digest() for p in folder.rglob("*") if p.is_file()}


@unittest.skipUnless(HAS_RUNTIME, "ONNX Runtime ve NumPy gerekli.")
class JuryIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="jury check ", dir=ROOT / "tests")
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.team = self.base / "team copy"
        self.team.mkdir()
        # Yalnızca üretim dosyalarını kopyala. Bağımsız test kümesine erişilmez.
        for name in ("evaluation", "src", "runtime", "model", "configs", "simulation"):
            shutil.copytree(ROOT / name, self.team / name, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(ROOT / "degerlendir.sh", self.team / "degerlendir.sh")
        self.dataset = self.team / "test-seti"
        make_fixture(self.dataset, seed=91237000, repeats=1)
        self.destination = self.base / "results area" / "cikti"

    def execute(self, **extra):
        return run_script(self.team, self.dataset, self.destination, self.base, **extra)

    def test_real_script_outside_team_offline_and_official_validator(self):
        original = _hashes(self.dataset)
        # Alt süreçte de ağ kullanımını reddet. Denetim kancasının yüklendiğini doğrula.
        guard = self.base / "guard"
        guard.mkdir()
        (guard / "sitecustomize.py").write_text(
            "import sys\n"
            "def offline(event, args):\n"
            "    if event.startswith('socket.') and event != 'socket.gethostname':\n"
            "        raise RuntimeError('network disabled')\n"
            "sys.addaudithook(offline)\n"
            "sys.modules.update(dict.fromkeys(('training', 'torch', 'onnx', 'sklearn')))\n"
            "print('offline-guard-active', file=sys.stderr)\n", encoding="utf-8",
        )
        import os
        paths = [str(guard)]
        if os.environ.get("PYTHONPATH"):
            paths.append(os.environ["PYTHONPATH"])
        result = self.execute(PYTHONPATH=os.pathsep.join(paths))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("offline-guard-active", result.stderr)
        self.assertEqual(original, _hashes(self.dataset))
        self.assertEqual({p.name for p in self.destination.iterdir()},
                         {"sonuc.json", "predictions.csv", "evaluation_details.json"})
        path = self.destination / "sonuc.json"
        payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=self.fail)
        self.assertEqual(official_result(path), payload)
        schema = json.loads((ROOT / "docs/sonuc.schema.json").read_text(encoding="utf-8"))
        self.assertTrue(set(schema["required"]) <= payload.keys() <= schema["properties"].keys())
        self.assertEqual(payload["metrik_adi"], "macro_f1")
        self.assertEqual(payload["ornek_sayisi"], 5)
        self.assertGreater(payload["fps"], 0)
        self.assertTrue(math.isfinite(payload["gecikme_p95_ms"]))
        details = json.loads((self.destination / "evaluation_details.json").read_text(encoding="utf-8"))
        self.assertEqual(details["data_origin"], "synthetic")
        self.assertEqual(details["model"]["execution_provider"], "CPUExecutionProvider")
        self.assertEqual(details["metrics"]["macro_f1"], payload["metrik_degeri"])
        self.assertEqual(details["performance"]["inference_ms"]["mean"], payload["gecikme_ort_ms"])
        with (self.destination / "predictions.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 5)
        self.assertEqual({r["filename"] for r in rows}, {p.name for p in (self.dataset / "ornekler").iterdir()})
        self.assertEqual(sum(r["reference"] == r["prediction"] for r in rows) / len(rows),
                         payload["ek_metrikler"]["accuracy"])

    def test_invalid_environment(self):
        for variable in ("TAKIM_DIZINI", "TEST_SETI", "CIKTI_DIZINI"):
            with self.subTest(variable=variable):
                result = self.execute(**{variable: " "})
                self.assertEqual(result.returncode, 2)
                self.assertIn(variable, result.stderr)
                self.assertFalse(self.destination.exists())

    def test_missing_or_modified_model_and_changed_scaling(self):
        model = self.team / "model/rad_sentinel.onnx"
        moved = model.rename(model.with_suffix(".original"))
        self.assertEqual(self.execute().returncode, 1)
        self.assertFalse(self.destination.exists())
        model.write_bytes(b"invalid")
        result = self.execute()
        self.assertEqual(result.returncode, 1)
        self.assertIn("SHA-256", result.stderr)
        self.assertFalse(self.destination.exists())
        moved.replace(model)
        config = self.team / "configs/preprocessing.json"
        content = json.loads(config.read_text(encoding="utf-8"))
        content["transformations"]["zscore"]["humidity_pct"]["mean"] += 1
        config.write_text(json.dumps(content), encoding="utf-8")
        self.assertEqual(self.execute().returncode, 1)
        self.assertFalse(self.destination.exists())

    def test_inference_failure_after_one_success_never_writes_a_score(self):
        # Sonlu FP64, FP32 aralığını aşar. Gerçek motor tensörü reddetmelidir.
        path = self.dataset / "ornekler/ornek_80001.csv"
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.reader(file))
        rows[1][rows[0].index("humidity_pct")] = "1e100"
        with path.open("w", encoding="utf-8", newline="") as file:
            csv.writer(file).writerows(rows)
        before = _hashes(self.dataset)
        result = self.execute()
        self.assertEqual(result.returncode, 1, result.stderr)
        error = json.loads(result.stderr.split("RAD-SENTINEL O1 ")[-1])
        self.assertEqual(error["stage"], "evaluation")
        self.assertEqual(error["total_samples"], 5)
        self.assertEqual(error["evaluated_samples"], 1)
        self.assertEqual(error["failed_samples"], 1)
        self.assertEqual(error["unprocessed_samples"], 3)
        self.assertEqual(list(self.destination.iterdir()), [])
        self.assertEqual(before, _hashes(self.dataset))
