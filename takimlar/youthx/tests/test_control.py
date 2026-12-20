from pathlib import Path
import unittest

from youthx.control import Controller, Observation, Settings, State

TEAM = Path(__file__).resolve().parents[1]


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.controller = Controller(Settings.load(TEAM / "config" / "simulation.json"))

    def clean(self, time_s, cm=0.0, latency=0.01):
        return self.controller.update(Observation(time_s - latency, time_s, cm, cm, 0, 0.1))

    def test_ready_does_not_move(self):
        for index in range(8):
            self.assertEqual(self.clean(1 + index * 0.05), 0)
        self.assertEqual(self.controller.state, State.READY)

    def test_gap_latches_without_allowing_more_motion(self):
        self.controller.arm()
        self.clean(1)
        self.assertEqual(self.clean(1.05, 1.01), 0)
        self.assertEqual(self.controller.reason, "kapsama_boslugu")
        self.assertEqual(self.clean(1.10), 0)
        with self.assertRaises(ValueError):
            self.controller.reset(confirmed=True, position_cm=1)
        self.controller.reset(confirmed=True, position_cm=0)
        self.assertEqual(self.controller.state, State.READY)

    def test_stale_inference_is_never_valid_coverage(self):
        self.clean(1)
        self.clean(1.3, cm=0.6, latency=0.22)
        self.assertEqual(self.controller.reason, "bayat_kare")
        self.assertEqual(self.controller.last_covered_cm, 0)

    def test_watchdog_latches_after_last_processed_frame(self):
        self.controller.arm()
        self.clean(1)
        self.assertEqual(self.controller.watchdog(1.31), 0)
        self.assertEqual(self.controller.state, State.FAULT_STOP)

    def test_defect_latches_at_last_clean_position(self):
        self.controller.arm()
        self.clean(1)
        result = self.controller.update(Observation(1.04, 1.05, 0.1, 0.11, 0.2, 0.99))
        self.assertEqual(result, 0)
        self.assertEqual(self.controller.state, State.DEFECT_STOP)
        self.assertEqual(self.controller.last_covered_cm, 0)

    def test_braking_headroom_uses_encoder_movement(self):
        self.controller.arm()
        self.clean(1)
        self.controller.update(Observation(1.04, 1.05, 0.2, 1.15, 8, 0.05))
        self.assertEqual(self.controller.reason, "frenleme_payi")
