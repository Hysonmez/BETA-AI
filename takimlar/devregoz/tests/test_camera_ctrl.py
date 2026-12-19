"""Focus/exposure lock: control parsing, value planning, read-back, and repeat after every camera open."""
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from devregoz import camera, camera_ctrl

NEW = """
User Controls

        white_balance_automatic 0x0098090c (bool)   : default=1 value=1
           power_line_frequency 0x00980918 (menu)   : min=0 max=2 default=2 value=2 (60 Hz)
      white_balance_temperature 0x0098091a (int)    : min=2000 max=6500 step=1 default=4000 value=4000 flags=inactive

Camera Controls

                  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=3 (Aperture Priority Mode)
         exposure_time_absolute 0x009a0902 (int)    : min=3 max=2047 step=1 default=250 value=250 flags=inactive
     exposure_dynamic_framerate 0x009a0903 (bool)   : default=0 value=1
                 focus_absolute 0x009a090a (int)    : min=0 max=250 step=5 default=0 value=0 flags=inactive
     focus_automatic_continuous 0x009a090c (bool)   : default=1 value=1
"""
OLD = NEW.replace("focus_automatic_continuous", "focus_auto").replace("auto_exposure", "exposure_auto")


class FakeDriver:
    """Keeps control values like a UVC driver; `stuck` names ignore writes."""

    def __init__(self, text, stuck=()):
        self.ctrls, self.stuck, self.order = camera_ctrl.parse_ctrls(text), stuck, []

    def __call__(self, device, *args):
        if args[0].startswith("--set-ctrl="):
            name, value = args[0].split("=", 1)[1].split("=")
            self.order.append(name)
            if name not in self.stuck:
                self.ctrls[name]["value"] = int(value)
            return ""
        return "\n".join(f"  {n} 0x00980918 (int) : " + " ".join(f"{k}={v}" for k, v in c.items())
                         for n, c in self.ctrls.items())


class CameraCtrlTest(unittest.TestCase):
    def test_plan_both_kernel_spellings(self):
        for text, auto in ((NEW, "focus_automatic_continuous"), (OLD, "focus_auto")):
            steps, missing = camera_ctrl.plan(camera_ctrl.parse_ctrls(text), odak=47, pozlama_us=31250, wb=4600)
            self.assertEqual(missing, [])
            names = [n for n, _ in steps]
            self.assertLess(names.index(auto), names.index("focus_absolute"))
            self.assertEqual(dict(steps)["focus_absolute"], 45)  # rounded to the driver's step
            self.assertEqual(dict(steps)["exposure_time_absolute"], 312)
            self.assertEqual((dict(steps)["power_line_frequency"], dict(steps)["exposure_dynamic_framerate"]), (1, 0))

    def test_fixed_focus_camera_is_reported(self):
        ctrls = {k: v for k, v in camera_ctrl.parse_ctrls(NEW).items() if not k.startswith("focus")}
        self.assertEqual(len(camera_ctrl.plan(ctrls, odak=45)[1]), 2)

    def test_apply_reads_back(self):
        good, stuck = FakeDriver(NEW), FakeDriver(NEW, stuck=("focus_absolute",))
        with mock.patch.object(camera_ctrl, "v4l2", good):
            self.assertEqual(camera_ctrl.apply("x", {"odak": 45}), [])
        with mock.patch.object(camera_ctrl, "v4l2", stuck):
            self.assertEqual(len(camera_ctrl.apply("x", {"odak": 45})), 1)

    def test_relock(self):
        with tempfile.TemporaryDirectory() as t:
            saved = Path(t) / "k.json"
            with mock.patch.object(camera_ctrl, "SAVED", saved), \
                    mock.patch.object(camera_ctrl, "v4l2", FakeDriver(NEW)) as drv:
                self.assertTrue(camera_ctrl.relock("x"))  # no saved file: base settings only
                self.assertEqual(drv.order, ["power_line_frequency", "exposure_dynamic_framerate"])
                saved.write_text(json.dumps({"odak": 45, "pozlama_us": None, "wb": None}), encoding="utf-8")
                self.assertTrue(camera_ctrl.relock("x"))
                saved.write_text("{bozuk", encoding="utf-8")
                self.assertFalse(camera_ctrl.relock("x"))

    @unittest.skipIf(os.name == "nt", "v4l2-ctl stub needs a POSIX shell")
    def test_main_saves_only_after_success(self):
        with tempfile.TemporaryDirectory() as t:
            stub = Path(t) / "v4l2-ctl"
            stub.write_text("#!/bin/sh\nexit 1\n")
            stub.chmod(0o755)
            saved = Path(t) / "k.json"
            with mock.patch.object(camera_ctrl, "SAVED", saved), \
                    mock.patch.dict(os.environ, {"PATH": f"{t}:{os.environ['PATH']}"}):
                self.assertEqual(camera_ctrl.main(["--kamera", "x", "--odak", "45"]), 1)
                self.assertFalse(saved.exists())
                with mock.patch.object(camera_ctrl, "v4l2", FakeDriver(NEW)):
                    self.assertEqual(camera_ctrl.main(["--kamera", "x", "--odak", "45"]), 0)
                self.assertEqual(json.loads(saved.read_text())["odak"], 45)

    def test_camera_relocks_after_every_open(self):
        frame, calls, twice = np.zeros((720, 1280, 3), np.uint8), [], threading.Event()

        class Cap:
            n = 0

            def read(self):
                self.n += 1
                return (True, frame) if self.n < 3 else (False, None)

            def release(self):
                pass

        def hook(device):
            calls.append(device)
            if len(calls) == 2:
                twice.set()

        with mock.patch.object(camera, "open_capture", lambda *a: Cap()), \
                mock.patch.object(camera, "LOST_AFTER_S", 0.02):
            cam = camera.Camera("kam", on_open=hook)
            try:
                self.assertTrue(twice.wait(5.0))
            finally:
                cam.close()
        self.assertEqual(set(calls), {"kam"})


if __name__ == "__main__":
    unittest.main()
