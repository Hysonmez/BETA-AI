"""Portable checks for numerical parity and proof-of-execution reporting."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from training import ti_final_run as run
from training import ti_final_build as build
from training.continuous110 import continuous

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/final21/ti"


class TIEvidence(unittest.TestCase):
    def test_only_closed_histories_enter_test(self):
        histories = [x[(j+1)*10-200:(j+1)*10] for _, ix, _, x in continuous() for j in ix]
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "windows.npy"
            np.save(f, np.asarray(histories, dtype="<f4"), allow_pickle=False)
            self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(), run.WINDOWS)

    def test_unchanged_model_and_dependencies(self):
        expected = json.loads((DOC / "hashes.json").read_text())
        self.assertEqual(expected["model"], build.sha(ROOT / "model/v20/transition.onnx"))
        self.assertEqual(expected["calibration_raw"], build.CAL)
        self.assertEqual(expected["files"]["windows.npy"], run.WINDOWS)
        self.assertNotEqual(expected["files"]["tidl8/subgraph_0_tidl_net.bin"],
                            expected["files"]["tidl16/subgraph_0_tidl_net.bin"])

    def test_calibration_expands_without_mutating_features(self):
        x = np.zeros((96, 548), dtype="f")
        x[:, 0] = 1.5
        x[:, 1] = -2.
        probes = build.calibration(x)
        self.assertEqual(probes.shape, x.shape)
        np.testing.assert_array_equal(probes[:, 0], 4.5)
        np.testing.assert_array_equal(probes[:, 1], -6.)
        np.testing.assert_array_equal(x[:, 1], -2.)
        for val in (np.nan, np.inf, 6.01):
            x[0, 0] = val
            with self.assertRaises(ValueError):
                build.calibration(x)
        with self.assertRaises(ValueError):
            build.calibration(np.zeros_like(x))

    def test_profile_rejects_silent_or_partial_fallback(self):
        def record(provider):
            return dict(cat="Node", name="TIDL_0_kernel_time",
                        args=dict(provider=provider, op_name="TIDL_0"))
        one, cpu = record(run.TI), record(run.CPU)
        self.assertEqual(run.backend([one] * 5, run.TI, 5)["kernels"], {"TIDL_0": 5})
        for trace in ([], [cpu]*5, [one]*4, [one]*5+[cpu], [dict(cat="Session")]):
            with self.assertRaises(RuntimeError):
                run.backend(trace, run.TI, 5)

    def test_report_matches_raw_data_and_is_labeled_emulation(self):
        for mode in run.MODES:
            summary = json.loads((DOC / mode / "summary.json").read_text())
            self.assertEqual(summary["environment"], "emulation")
            self.assertEqual(summary["model_sha256"], run.MODEL)
            self.assertEqual(summary["input_sha256"], run.WINDOWS)
            self.assertEqual(summary["graph_profile"]["provider"],
                             run.TI if mode.startswith("tidl") else run.CPU)
            self.assertLess(summary["split_cpu_max_absolute_error"], 1e-4)
            with (DOC / mode / "raw.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), summary["repeats"] * summary["histories"])
            self.assertEqual([int(r["history"]) for r in rows], list(range(173)) * summary["repeats"])
            for channel in run.OUTPUTS:
                reported = [float(r["abs_"+channel]) for r in rows]
                actual = [abs(float(r["actual_"+channel]) - float(r["cpu_"+channel])) for r in rows]
                np.testing.assert_allclose(reported, actual, atol=1e-5, rtol=1e-5)
                self.assertAlmostEqual(summary["absolute_error"][channel]["mean"],
                                       float(np.mean(reported)))
            duration = [float(r["total_ms"]) for r in rows]
            self.assertAlmostEqual(summary["end_to_end_ms"]["p95"], np.percentile(duration, 95))

    @unittest.skipUnless(importlib.util.find_spec("onnx"), "optional compiler dependencies")
    def test_generated_float_split_matches_frozen_model(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            original = ROOT / "model/v20/transition.onnx"
            build.make_graphs(original, tmp)
            split = run.Pipeline(tmp, "split")
            direct = run.session(original.parent, "transition", "cpu")
            for _, indices, _, x in continuous():
                end = (indices[0] + 1) * 10
                v = np.asarray(x[end-200:end], dtype="f")
                expected = direct.run(None, {"raw": v[None]})[0][0]
                actual, logits, _ = split.run(v)
                self.assertEqual(logits.shape, (30,))
                np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-5)

    def test_checked_inventory_rejects_altered_digest(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            inventory = json.loads((DOC / "hashes.json").read_text())
            inventory["files"]["windows.npy"] = "0" * 64
            (tmp / "hashes.json").write_text(json.dumps(inventory))
            with self.assertRaises(ValueError):
                run.checked(tmp)
