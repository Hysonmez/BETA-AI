import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from helpers import make_team, manifest_dict

from devregoz import manifest


class ManifestTest(unittest.TestCase):
    def parse(self, **changes):
        return manifest.parse(manifest_dict(**changes), Path(tempfile.gettempdir()) / "team")

    def test_valid_draft(self):
        m = self.parse()
        self.assertEqual(m.num_classes, len(manifest.CLASSES))
        self.assertEqual(m.input_size_px, 640)

    def test_rejections(self):
        bad = [dict(input__dtype="flaot"), dict(output__box_space="normalized"), dict(files__onnx="../x.onnx"),
               dict(files__onnx="/abs/x.onnx"), dict(input__dtype="uint8", input__mean=[1, 0, 0]),
               dict(input__scale=[1, 0, 1]), dict(input__mean=[0, 0, float("nan")]),
               dict(thresholds__max_det=True), dict(thresholds__eval_conf=0.5, thresholds__live_conf=0.4),
               dict(classes=["usb"]), dict(schema_version=1), dict(tidl__core_number=0),
               dict(output__names=["dets"]), dict(input__layout="NHWC"), dict(input__size=600),
               dict(test_set__count=0)]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(manifest.ManifestError):
                self.parse(**change)

    def test_release_requires_provenance(self):
        with self.assertRaises(manifest.ManifestError):
            self.parse(durum="yayin")

    def test_verify_files_hash_and_artifacts(self):
        with tempfile.TemporaryDirectory() as t:
            path = make_team(Path(t))
            m = manifest.load(path)
            self.assertEqual(manifest.verify_files(m, require_artifacts=False), ["model.onnx"])
            with self.assertRaises(manifest.ManifestError):
                manifest.verify_files(m)  # artifacts missing
            art = Path(t) / "model" / "artifacts"
            art.mkdir()
            (art / "subgraph_0_tidl_net.bin").write_bytes((0x20250429).to_bytes(4, "little") + b"x")
            (art / "subgraph_0_tidl_io_1.bin").write_bytes(b"io")
            with self.assertRaises(manifest.ManifestError):
                manifest.verify_files(m)  # artifacts not hashed
            from helpers import write_sha256
            write_sha256(Path(t) / "model", ["model.onnx", "artifacts/subgraph_0_tidl_net.bin",
                                             "artifacts/subgraph_0_tidl_io_1.bin"])
            self.assertEqual(len(manifest.verify_files(m)), 3)
            self.assertEqual(manifest.tidl_net_header(art / "subgraph_0_tidl_net.bin"), "0x20250429")
            (Path(t) / "model" / "model.onnx").write_bytes(b"changed")
            with self.assertRaises(manifest.ManifestError):
                manifest.verify_files(m)

    def test_shipped_manifest_parses(self):
        shipped = Path(__file__).resolve().parents[1] / "model" / "manifest.json"
        m = manifest.parse(json.loads(shipped.read_text(encoding="utf-8")), shipped.parents[1])
        self.assertEqual(m.classes, manifest.CLASSES)
        self.assertEqual((m.eval_conf, m.nms_iou, m.max_det), (0.01, 0.45, 200))
        self.assertEqual(m.c7x_firmware_version, "11_00_00_00")
        self.assertIsInstance(np.float64(m.live_conf), np.float64)


if __name__ == "__main__":
    unittest.main()
