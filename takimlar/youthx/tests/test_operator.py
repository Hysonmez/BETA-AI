from pathlib import Path
import sys
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from inspection_demo import fixtures
from youthx.operator import CLEAN_FRAMES, UNCERTAIN_FRAMES, CheckedFrame, Station, crop_references
from youthx.references import ReferenceModel, region_bounds


class OperatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.references = ReferenceModel(fixtures(100, 4))
        cls.samples = {photo.label: photo.pixels for photo in fixtures(1000, 1)}

    def ready_station(self):
        station = Station(self.references)
        for number in range(1, CLEAN_FRAMES + 1):
            station.receive(self.samples["fabric"], time.monotonic(), number)
        station.command("start")
        return station

    def test_held_out_defect_types_trigger_a_latched_stop(self):
        for label in ("oil", "scratch", "hole", "discoloration"):
            with self.subTest(label=label):
                station = self.ready_station()
                number = CLEAN_FRAMES + 1
                station.receive(self.samples[label], time.monotonic(), number)
                result = station.snapshot()
                self.assertEqual(result["status"], "stop")
                self.assertEqual(station.reason, "defect")
                self.assertEqual(result["evidence"].number, number)
                self.assertEqual(result["evidence"].defects[0].kind, label)
                self.assertIs(result["evidence"].pixels, self.samples[label])
                with self.assertRaises(ValueError):
                    station.command("reset")
                with self.assertRaises(ValueError):
                    station.command("start")

    def test_clean_frames_allow_acknowledgment_but_never_resume_automatically(self):
        station = self.ready_station()
        evidence_number = CLEAN_FRAMES + 1
        station.receive(self.samples["oil"], time.monotonic(), evidence_number)
        for number in range(evidence_number + 1, evidence_number + CLEAN_FRAMES + 1):
            station.receive(self.samples["fabric"], time.monotonic(), number)
        snapshot = station.snapshot()
        self.assertEqual(snapshot["status"], "stop")
        self.assertEqual(snapshot["evidence"].number, evidence_number)
        self.assertEqual(snapshot["live"].number, number)
        self.assertTrue(snapshot["ready"])
        station.command("reset")
        self.assertEqual(station.snapshot()["status"], "ready")

    def test_missing_fabric_and_camera_failure_stop_running_inspection(self):
        station = self.ready_station()
        station.receive(self.samples["background"], time.monotonic(), CLEAN_FRAMES + 1)
        self.assertEqual(station.reason, "target")
        station = self.ready_station()
        station.camera_failed("unplugged")
        self.assertEqual(station.reason, "camera")
        self.assertFalse(station.snapshot()["fresh"])

    def test_stale_frames_are_never_used_as_clearance(self):
        station = self.ready_station()
        now = time.monotonic() + 2
        station.update(CheckedFrame(CLEAN_FRAMES + 1, now - 1, now, "fabric", [], ""))
        self.assertEqual(station.reason, "camera")
        self.assertEqual(station.clean_frames, 0)

    def test_inspection_area_maps_detected_boxes_into_full_frame(self):
        roi = (40, 10, 240, 160)
        references = ReferenceModel(crop_references(fixtures(100, 4), roi))
        station = Station(references, roi=roi)
        pixels = self.samples["hole"]
        station.receive(pixels, time.monotonic(), 1)
        frame = station.snapshot()["live"]
        self.assertEqual(frame.defects[0].kind, "hole")
        self.assertIs(frame.pixels, pixels)
        left, top, right, bottom = region_bounds(frame.defects[0].region)
        self.assertGreater(left, 125)
        self.assertGreater(top, 100)
        self.assertLess(right, 170)
        self.assertLess(bottom, 140)

    def test_single_uncertain_frame_is_tolerated_but_a_persistent_loss_stops(self):
        station = self.ready_station()
        for index in range(UNCERTAIN_FRAMES):
            now = time.monotonic()
            station.update(CheckedFrame(CLEAN_FRAMES + 1 + index, now, now, "unknown", [], self.samples["fabric"]))
            if index == 0:
                self.assertEqual(station.snapshot()["status"], "run")
        self.assertEqual(station.reason, "target")
