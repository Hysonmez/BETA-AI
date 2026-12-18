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

    def test_cross_class_overlap_does_not_spawn_duplicate_track(self):
        """Ayni fiziksel cisim uzerinde farkli siniflarin cift iz acmasini onler."""
        ft = trk_mod.FODTracker(high_thresh=0.25, min_hits=1, max_age=5)
        b_cutter = np.array([200.0, 200.0, 420.0, 320.0], dtype=np.float32)
        b_wire = np.array([205.0, 202.0, 418.0, 318.0], dtype=np.float32)

        res1 = ft.update([b_cutter], [0.85], [7], now=1.0)
        self.assertEqual(len(res1), 1)
        self.assertEqual(res1[0]["class_id"], 7)

        # Overlapping lower-score Wire must not spawn a second duplicate track
        res2 = ft.update([b_cutter, b_wire], [0.82, 0.45], [7, 28], now=1.05)
        self.assertEqual(len(res2), 1)
        self.assertEqual(res2[0]["class_id"], 7)

        # UnknownFOD (-1) track should upgrade cleanly to real class when matched by overlap
        ft2 = trk_mod.FODTracker(high_thresh=0.25, min_hits=1, max_age=5)
        r_unk = ft2.update([b_cutter], [0.35], [-1], now=2.0)
        self.assertEqual(len(r_unk), 1)
        self.assertEqual(r_unk[0]["class_id"], -1)
        r_upg = ft2.update([b_wire], [0.78], [7], now=2.05)
        self.assertEqual(len(r_upg), 1)
        self.assertEqual(r_upg[0]["class_id"], 7)


class TestStaticBackgroundPersistence(unittest.TestCase):
    def test_bg_ref_disk_persistence_save_reload_clear(self):
        """BG-REF referansinin bg_ref.npz dosyasina yazilip yeniden yuklenmesini dogrular."""
        with tempfile.TemporaryDirectory() as tmp:
            bg_path = Path(tmp) / "bg_ref.npz"
            cal = trk_mod.StaticBackgroundCalibrator(duration_sec=0.05, save_path=bg_path)
            empty = np.full((360, 640, 3), (45, 45, 45), dtype=np.uint8)
            cal.trigger_calibration(duration_sec=0.05, now=10.0)
            for _ in range(5):
                cal.observe_frame(empty)
            cal._finalize()
            self.assertTrue(cal.has_pixel_reference)
            self.assertTrue(bg_path.is_file())

            # Fresh instance reloads automatically from disk
            cal2 = trk_mod.StaticBackgroundCalibrator(duration_sec=0.0, save_path=bg_path)
            self.assertTrue(cal2.has_pixel_reference)
            cal2.clear_calibration()
            self.assertFalse(cal2.has_pixel_reference)
            self.assertFalse(bg_path.is_file())


class TestChamsOverlay(unittest.TestCase):
    def test_chams_overlay_renders_clean_silhouette(self):
        """CS2 Chams siluet boyama fonksiyonunun hatasiz pikselleri boyadigini dogrular."""
        import infer as inf_mod

        frame = np.full((360, 640, 3), (40, 40, 40), dtype=np.uint8)
        frame[120:220, 240:380] = (30, 80, 210)
        before = frame.copy()
        trk = {"box": np.array([230.0, 110.0, 390.0, 230.0], dtype=np.float32), "track_id": 1, "score": 0.91}
        inf_mod.render_chams_overlay(frame, trk, "Cutter", "CRITICAL", "B2", (640, 360))
        self.assertGreater(int(np.count_nonzero(np.any(frame != before, axis=2))), 500)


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
