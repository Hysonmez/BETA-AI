import threading
import time
import unittest

import numpy as np

from devregoz import camera


class SlotTest(unittest.TestCase):
    def test_newest_frame_and_timeout(self):
        slot = camera.FrameSlot()
        frame, seq, _ = slot.get(0, 0.05)
        self.assertIsNone(frame)
        slot.put(np.zeros((1,), np.uint8))
        slot.put(np.ones((1,), np.uint8))
        frame, seq, t = slot.get(0, 0.05)
        self.assertEqual((int(frame[0]), seq), (1, 2))
        self.assertIsNone(slot.get(seq, 0.05)[0])  # no stale frame returned as new
        self.assertGreater(t, 0)

    def test_waiting_reader_wakes(self):
        slot = camera.FrameSlot()
        threading.Timer(0.05, lambda: slot.put(np.zeros(1))).start()
        t0 = time.monotonic()
        frame, seq, _ = slot.get(0, 1.0)
        self.assertIsNotNone(frame)
        self.assertLess(time.monotonic() - t0, 0.5)


class PipelineTest(unittest.TestCase):
    def test_pipeline_string(self):
        s = camera.gst_pipeline("/dev/video0")
        self.assertIn("image/jpeg,width=1280,height=720,framerate=30/1", s)
        self.assertIn("appsink drop=true max-buffers=1", s)


if __name__ == "__main__":
    unittest.main()
