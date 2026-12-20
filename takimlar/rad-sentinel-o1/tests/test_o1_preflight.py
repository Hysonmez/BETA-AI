"""Salt okunur ortam denetimi için bağımsız, donanımsız testler."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from deployment.o1 import preflight


class PreflightTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent))
        self.root = Path(tmp)
        stack.enter_context(patch.object(preflight, "ROOT", self.root))
        stack.enter_context(patch.dict(os.environ, {
            "RAD_SENTINEL_ARTIFACTS": "", "SOC": "private-soc-value",
            "TIDL_TOOLS_PATH": str(self.root), "PRIVATE_TOKEN": "never-report",
        }))
        self.device = stack.enter_context(patch.object(preflight, "detect_platform"))
        self.device.return_value = {
            "system": "Unknown", "machine": "other", "environment": "unsupported",
            "is_o1": False, "model_recognized": False, "soc_recognized": False,
        }
        self.load = stack.enter_context(patch.object(preflight, "import_module"))
        self.load.side_effect = ImportError(str(self.root))
        self.version = stack.enter_context(patch.object(preflight.metadata, "version"))
        self.version.side_effect = preflight.metadata.PackageNotFoundError("absent")

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = preflight.main(list(args))
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(len(out.getvalue().splitlines()), 1)
        self.assertNotIn(self.root.name, out.getvalue())
        return code, json.loads(out.getvalue())

    def test_unsupported_machine_and_missing_ort_are_inspectable(self):
        code, report = self.run_cli()
        self.assertEqual((code, report["status"]), (0, "inspected"))
        self.assertEqual(report["platform"]["environment"], "unsupported")
        self.assertFalse(report["o1_compatibility_verified"])
        self.assertFalse(report["tidl_execution_verified"])
        self.assertIsNone(report["sdk_packages"])
        self.assertIsNone(report["available_memory_bytes"])
        self.assertFalse(report["onnxruntime"]["imported"])
        self.assertIsNone(report["onnxruntime"]["available_providers"])
        self.assertEqual(report["python_packages"], {"numpy": None, "onnxruntime": None})
        self.assertFalse(any(report["files"].values()))
        self.assertEqual(report["artifacts"], {
            "source": "default", "path": "model/tidl_artifacts",
            "exists": False, "nonempty": False,
        })
        self.assertFalse((self.root / "model").exists())

    def test_pc_requirement_fails_even_when_ort_lists_providers(self):
        self.device.return_value.update(system="Linux", machine="x86_64",
                                        environment="linux_cpu_reference")
        ort = Mock(__version__="1.20.1")
        ort.get_available_providers.return_value = ["AzureExecutionProvider", "CPUExecutionProvider"]

        def noisy_import(name):
            print("diagnostic", self.root)
            return ort

        self.load.side_effect = noisy_import
        with patch.object(preflight, "_sdk_packages", return_value=None):
            code, report = self.run_cli("--require-o1")
        self.load.assert_called_once_with("onnxruntime")
        ort.InferenceSession.assert_not_called()
        self.assertEqual(code, 1)
        self.assertTrue(report["o1_required"])
        self.assertFalse(report["platform"]["is_o1"])
        self.assertEqual(report["onnxruntime"], {
            "imported": True, "version": "1.20.1",
            "available_providers": ["AzureExecutionProvider", "CPUExecutionProvider"],
        })

    def test_private_paths_environment_values_and_package_urls_are_omitted(self):
        self.version.side_effect = None
        self.version.return_value = "1.0 @ https://private.example.invalid"
        os.environ["RAD_SENTINEL_ARTIFACTS"] = str(self.root / "missing")
        _, report = self.run_cli()
        self.assertEqual(report["artifacts"]["source"], "environment")
        self.assertIsNone(report["artifacts"]["path"])
        self.assertTrue(report["environment_present"]["TIDL_TOOLS_PATH"])
        self.assertTrue(report["environment_present"]["SOC"])
        for item in ("private-soc-value", "PRIVATE_TOKEN", "never-report", "private.example.invalid"):
            self.assertNotIn(item, json.dumps(report))
        _, override = self.run_cli("--artifacts", str(self.root))
        self.assertEqual(override["artifacts"], {
            "source": "argument", "path": None, "exists": True, "nonempty": False,
        })

    def test_linux_memavailable_in_kib_not_memfree(self):
        with patch.object(Path, "read_text") as read:
            read.return_value = "MemFree: 64 kB\nMemAvailable:   1234 kB\n"
            self.assertEqual(preflight._available_memory("Linux"), 1234 * 1024)
            read.return_value = "MemFree: 64 kB\nMemAvailable: n/a\n"
            self.assertIsNone(preflight._available_memory("Linux"))
            read.side_effect = PermissionError()
            self.assertIsNone(preflight._available_memory("Linux"))

    def test_unreadable_paths_and_failed_provider_probe_do_not_leak_errors(self):
        error = PermissionError(str(self.root))
        ort = Mock(__version__="1.20.1")
        ort.get_available_providers.side_effect = error
        self.load.side_effect = None
        self.load.return_value = ort
        with patch.object(preflight.shutil, "disk_usage", side_effect=error), \
                patch.object(Path, "is_file", side_effect=error), \
                patch.object(Path, "iterdir", side_effect=error):
            code, report = self.run_cli("--artifacts", str(self.root))
        self.assertEqual(code, 0)
        self.assertIsNone(report["disk_free_bytes"])
        self.assertTrue(all(value is None for value in report["files"].values()))
        self.assertIsNone(report["artifacts"]["nonempty"])
        self.assertTrue(report["onnxruntime"]["imported"])
        self.assertIsNone(report["onnxruntime"]["available_providers"])

    def test_partial_dpkg_output_only_reports_installed_reference_packages(self):
        output = (
            "t3-gem-o1-edgeai\tinstalled\t11.0.0-1\n"
            "t3-edgeai-dev\tconfig-files\t11.0.0-1\n"
            "unrelated\tinstalled\t1\n"
            "bad record\n"
        )
        with patch.object(subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 1, output)
            packages = preflight._sdk_packages("Linux")
            self.assertEqual(set(packages), set(preflight.SDK_PACKAGES))
            self.assertEqual(packages["t3-gem-o1-edgeai"], "11.0.0-1")
            self.assertIsNone(packages["t3-edgeai-dev"])
            self.assertIsNone(packages["arm-tidl-j722s"])
            self.assertEqual(run.call_args.args[0][:2], ["/usr/bin/dpkg-query", "-W"])
            run.side_effect = FileNotFoundError()
            self.assertIsNone(preflight._sdk_packages("Linux"))
            run.reset_mock()
            self.assertIsNone(preflight._sdk_packages("Windows"))
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
