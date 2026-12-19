import json
import threading
import time
import unittest
import urllib.error
import urllib.request

from devregoz import stream


class StreamTest(unittest.TestCase):
    def setUp(self):
        self.hub = stream.Hub()
        self.srv = stream.serve(self.hub, "127.0.0.1", 0)
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def post(self, body: bytes):
        req = urllib.request.Request(self.base + "/goruntu", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=2) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    def test_binds_loopback_and_refuses_uploads_with_a_camera(self):
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")
        self.assertEqual(self.post(b"x"), 404)

    def test_stream_sends_each_frame_once(self):
        self.hub.publish(b"\xff\xd8one\xff\xd9", {"seq": 1})
        got = []

        def reader():
            with urllib.request.urlopen(self.base + "/stream", timeout=5) as r:
                buf = b""
                while buf.count(b"--kare") < 2:
                    buf += r.read1(4096)
                got.append(buf)

        th = threading.Thread(target=reader)
        th.start()
        time.sleep(0.3)
        self.hub.publish(b"\xff\xd8two\xff\xd9", {"seq": 2})
        th.join(timeout=5)
        self.assertTrue(got)
        self.assertEqual(got[0].count(b"one"), 1)  # current frame once, never repeated
        self.assertEqual(got[0].count(b"two"), 1)

    def test_page_is_self_contained_and_classes_have_colors(self):
        from devregoz import demo

        with urllib.request.urlopen(self.base + "/", timeout=2) as r:
            page = r.read().decode("utf-8")
        self.assertIn('src="/stream"', page)
        self.assertNotRegex(page, r"https?://")  # the board may be offline
        self.hub.classes = demo.class_info(list(demo.LABELS))
        with urllib.request.urlopen(self.base + "/siniflar", timeout=2) as r:
            info = json.load(r)["siniflar"]
        self.assertEqual(len({c["renk"] for c in info}), len(demo.LABELS))

    def test_draw_keeps_every_box_but_skips_covering_labels(self):
        import numpy as np

        from devregoz import demo

        dets = np.array([[100, 100, 130, 130, 0.9, 4], [104, 102, 134, 132, 0.8, 4], [400, 300, 460, 360, 0.7, 0]])
        img = demo.draw(np.zeros((720, 1280, 3), np.uint8), dets, list(demo.LABELS), scores=False)
        self.assertEqual(tuple(img[131, 120]), demo.COLORS[4])  # second box drawn although its label is skipped
        self.assertEqual(tuple(img[300, 430]), demo.COLORS[0])

    def test_area_outline_matches_model_crop(self):
        import numpy as np

        from devregoz import demo

        img = demo.draw_area(np.zeros((720, 1280, 3), np.uint8), 640)
        self.assertTrue(img[360, 283].any() and img[360, 996].any())
        self.assertFalse(img[360, 640].any())
        lit = demo.draw_area(np.full((720, 1280, 3), 90, np.uint8), 640)
        self.assertEqual((lit[360, 100, 0], lit[360, 640, 0]), (0, 90))

    def test_viewer_draws_last_boxes_on_every_new_frame(self):
        from types import SimpleNamespace

        import numpy as np

        from devregoz import demo

        m = SimpleNamespace(input_size_px=640, classes=list(demo.LABELS))
        v = demo.Viewer(self.hub, m, 640)
        v.show(np.zeros((720, 1280, 3), np.uint8))
        self.assertEqual(self.hub.status, {})  # nothing before the first detection
        v.latest = (np.array([[400, 300, 460, 360, 0.7, 0]]), {"t_capture_ns": 0, "gecikme_ms": {"total": 1.0}})
        for _ in range(2):
            v.show(np.zeros((720, 1280, 3), np.uint8))
        self.assertEqual(self.hub._seq, 2)
        self.assertEqual(sorted(self.hub.status["gecikme_ms"]), ["draw", "total"])

    def test_status_json(self):
        self.hub.publish(b"x", {"kamera": "streaming", "seq": 3})
        with urllib.request.urlopen(self.base + "/durum", timeout=2) as r:
            self.assertEqual(json.load(r)["seq"], 3)


if __name__ == "__main__":
    unittest.main()
