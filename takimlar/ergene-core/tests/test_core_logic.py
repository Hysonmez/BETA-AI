"""ErgeneCore cekirdek takip, IMU sarsinti korumasi ve olay yonetimi birim testleri."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import tracker as trk_mod
import web_radar


class TestFODTracker(unittest.TestCase):
    def test_confirmed_track_survives_low_confidence_hysteresis(self):
        """BUG-2 regresyon testi: onayli iz dusuk guvenli karelerde aninda olmemeli."""
        ft = trk_mod.FODTracker(high_thresh=0.30, min_hits=3, max_age=5)
        box = np.array([100.0, 100.0, 150.0, 150.0], dtype=np.float32)

        for i in range(3):
            confirmed = ft.update([box], [0.85], [3], now=1.0 + i * 0.033)
        self.assertEqual(len(confirmed), 1)
        tid = confirmed[0]["track_id"]

        for i in range(6):
            confirmed = ft.update([box], [0.14], [3], now=1.1 + i * 0.033)
            self.assertEqual(len(confirmed), 1, f"Iz {i + 1}. dusuk karede erken oldu!")
            self.assertEqual(confirmed[0]["track_id"], tid)

        for i in range(3):
            confirmed = ft.update([box], [0.14], [3], now=1.4 + i * 0.033)
        self.assertEqual(len(confirmed), 0)

    def test_imu_shaking_preserves_stationary_speed_ema(self):
        """BUG-3 regresyon testi: IMU sarsintisi sirasinda norm_speed kirlenmemeli."""
        ft = trk_mod.FODTracker(high_thresh=0.30, min_hits=1, max_age=5)
        b1 = np.array([100.0, 100.0, 180.0, 180.0], dtype=np.float32)
        b_shake = np.array([125.0, 115.0, 205.0, 195.0], dtype=np.float32)

        res = ft.update([b1], [0.80], [3], now=1.0, frame_wh=(1280, 720), imu_shaking=False)
        self.assertEqual(res[0]["state"], "STATIONARY")
        speed_before = res[0]["norm_speed"]

        res_shake = ft.update([b_shake], [0.80], [3], now=1.033, frame_wh=(1280, 720), imu_shaking=True)
        self.assertEqual(res_shake[0]["state"], "STATIONARY")
        self.assertAlmostEqual(res_shake[0]["norm_speed"], speed_before, places=6)

        res_after = ft.update([b_shake], [0.80], [3], now=1.066, frame_wh=(1280, 720), imu_shaking=False)
        self.assertEqual(res_after[0]["state"], "STATIONARY")


class TestIncidentManager(unittest.TestCase):
    def test_snapshot_rotation_clears_stale_urls(self):
        """BUG-4 regresyon testi: silinen snapshot URL'leri None olmali."""
        with tempfile.TemporaryDirectory() as tmp:
            mgr = web_radar.IncidentManager(snapshot_dir=tmp, max_events=5, max_snapshots=2)
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            classes = ["Bolt"]
            try:
                for tid in range(1, 6):
                    trk = {
                        "track_id": tid,
                        "class_id": 0,
                        "box": np.array([20.0, 20.0, 60.0, 60.0], dtype=np.float32),
                        "score": 0.85,
                        "dwell_sec": 1.0,
                        "state": "STATIONARY",
                        "snapshot_saved": False,
                    }
                    mgr.update([trk], classes, (160, 120), frame=frame, imu_shaking=False)
                    time.sleep(0.05)
                time.sleep(0.25)
                events = mgr.snapshot_events()
                self.assertEqual(len(events), 5)
                disk_files = {f"/snapshots/{p.name}" for p in Path(tmp).glob("*.jpg")}
                self.assertLessEqual(len(disk_files), 2)
                for ev in events:
                    if ev["snapshot_url"] is not None:
                        self.assertIn(ev["snapshot_url"], disk_files)
            finally:
                if mgr._snap_writer is not None:
                    mgr._snap_writer.stop()


class TestHelpers(unittest.TestCase):
    def test_sector_mapping(self):
        code, label, idx = trk_mod.compute_sector([10.0, 10.0, 50.0, 50.0], (1280, 720))
        self.assertEqual((code, label, idx), ("A1", "SOL-UZAK", 0))


class TestCameraISPController(unittest.TestCase):
    def test_geometry_color_presets_and_json_persistence(self):
        import camera as cam_mod

        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "camera_isp.json"
            isp = cam_mod.CameraISPController(config_path=cfg_p)
            snap = isp.update({"flip_h": True, "rotate_deg": 90, "vibrance": 1.8, "brightness": 10}, persist=True)
            self.assertTrue(snap["settings"]["flip_h"])
            self.assertEqual(snap["settings"]["rotate_deg"], 90)
            self.assertTrue(cfg_p.is_file())

            # Reload from JSON and verify persistence
            isp2 = cam_mod.CameraISPController(config_path=cfg_p)
            self.assertTrue(isp2.snapshot()["settings"]["flip_h"])
            self.assertEqual(isp2.snapshot()["settings"]["rotate_deg"], 90)

            # Frame transform + live metrics check
            frame = np.full((120, 160, 3), (80, 110, 140), dtype=np.uint8)
            out = isp2.apply_to_frame(frame, is_raw_csi=False)
            self.assertEqual(out.shape, (160, 120, 3))
            self.assertGreater(isp2.snapshot()["metrics"]["luma_mean"], 0.0)

            # Preset + reset
            p_snap = isp2.apply_preset("yuksek_kontrast", persist=True)
            self.assertAlmostEqual(p_snap["settings"]["vibrance"], 1.65, places=2)
            r_snap = isp2.reset(persist=True)
            self.assertFalse(r_snap["settings"]["flip_h"])
            self.assertEqual(r_snap["settings"]["rotate_deg"], 0)


if __name__ == "__main__":
    unittest.main()
