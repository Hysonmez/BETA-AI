import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from helpers import make_team, write_jpeg

from devregoz import camera, stream

SRC = Path(__file__).resolve().parents[1] / "src"


class ImageSourceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_folder_cycle_rescan_and_push(self):
        write_jpeg(self.t / "a.jpg", 720, 10)
        (self.t / "notes.txt").write_text("x")
        src = camera.ImageSource(self.t, period_s=0.01)
        f, seq, _ = src.latest(0, 0.5)
        self.assertEqual((f.shape, seq, src.current.name), ((720, 720, 3), 1, "a.jpg"))
        write_jpeg(self.t / "b.jpg", 640, 20)  # copied in later (scp)
        names = []
        for _ in range(3):
            f, seq, _ = src.latest(seq, 0.5)
            names.append(src.current.name)
        self.assertIn("b.jpg", names)
        src.push(np.full((100, 200, 3), 7, np.uint8))
        f, seq2, _ = src.latest(seq, 0.5)
        self.assertEqual(f.shape, (100, 200, 3))
        f, _, _ = src.latest(seq2, 0.5)
        self.assertEqual(f.shape, (100, 200, 3))  # upload repeats until the next upload
        with self.assertRaises(ValueError):
            src.push(np.zeros((10, 10), np.uint8))

    def test_waiting_without_images(self):
        src = camera.ImageSource(None, period_s=0.01)
        f, seq, _ = src.latest(5, 0.05)
        self.assertIsNone(f)
        self.assertEqual((seq, src.state), (5, "waiting"))
        self.assertEqual(camera.list_images(self.t / "missing"), [])


class UploadEndpointTest(unittest.TestCase):
    def setUp(self):
        self.hub = stream.Hub([])
        self.srv = stream.serve(self.hub, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/goruntu"

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def post(self, body: bytes):
        req = urllib.request.Request(self.url, data=body, method="POST", headers={"Content-Type": "image/jpeg"})
        try:
            with urllib.request.urlopen(req, timeout=2) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_camera_mode_rejects_upload(self):
        self.assertEqual(self.post(b"abc")[0], 404)

    def test_upload_ok_and_bad(self):
        def on_image(data):
            if data != b"good":
                raise ValueError("bad")
            return 640, 480

        self.hub.on_image = on_image
        self.assertEqual(self.post(b"good"), (200, {"genislik": 640, "yukseklik": 480}))
        self.assertEqual(self.post(b"nope")[0], 400)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class CameralessEndToEndTest(unittest.TestCase):
    """CPU + constant ONNX: annotate CLI and the live demo in image mode (upload + folder)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        dets = np.array([[64, 64, 320, 320, 0.9]], np.float32)
        self.man = make_team(self.t / "team", dets, np.array([2], np.int64))
        self.img = self.t / "img"
        self.img.mkdir()
        write_jpeg(self.img / "zybo_01.jpg", 720, 90)
        self.env = dict(os.environ, PYTHONPATH=str(SRC))

    def tearDown(self):
        self.tmp.cleanup()

    def test_annotate_cli(self):
        out = self.t / "out"
        r = subprocess.run([sys.executable, "-m", "devregoz.annotate", "--goruntu", str(self.img), "--cikti", str(out),
                            "--manifest", str(self.man), "--mod", "cpu"], env=self.env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        j = json.loads((out / "zybo_01.json").read_text(encoding="utf-8"))
        self.assertEqual(j["sayim"]["ethernet"], 1)
        self.assertAlmostEqual(j["tespitler"][0][0], 72.0, places=3)  # 64 * 720/640
        self.assertTrue((out / "zybo_01_tespit.jpg").is_file())
        r = subprocess.run([sys.executable, "-m", "devregoz.annotate", "--goruntu", str(self.t / "none"),
                            "--cikti", str(out), "--manifest", str(self.man), "--mod", "cpu"],
                           env=self.env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 4)

    def test_demo_image_mode(self):
        port = free_port()
        p = subprocess.Popen([sys.executable, "-m", "devregoz.demo", "--kaynak", "goruntu", "--goruntu", str(self.img),
                              "--goruntu-aralik-s", "0.2", "--manifest", str(self.man), "--beklenen",
                              str(self.t / "yok.json"), "--mod", "cpu", "--port", str(port)],
                             env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            base = f"http://127.0.0.1:{port}"
            status = {}
            for _ in range(100):
                try:
                    with urllib.request.urlopen(base + "/durum", timeout=1) as r:
                        status = json.loads(r.read())
                    if status.get("islenen_kare", 0) >= 2:
                        break
                except (urllib.error.URLError, ConnectionError, json.JSONDecodeError):
                    pass
                time.sleep(0.1)
            self.assertGreaterEqual(status.get("islenen_kare", 0), 2, status)
            self.assertEqual((status["kaynak"], status["goruntu"], status["saglayici"]),
                             ("goruntu", "zybo_01.jpg", "CPU"))
            self.assertEqual({r["sinif"]: r["bulunan"] for r in status["sayim"]}["ethernet"], 1)
            with urllib.request.urlopen(base + "/siniflar", timeout=1) as r:
                self.assertTrue(json.loads(r.read())["goruntu_yukleme"])
            import cv2

            ok, buf = cv2.imencode(".png", np.full((300, 400, 3), 50, np.uint8))
            req = urllib.request.Request(base + "/goruntu", data=buf.tobytes(), method="POST",
                                         headers={"Content-Type": "image/png"})
            with urllib.request.urlopen(req, timeout=2) as r:
                self.assertEqual(json.loads(r.read()), {"genislik": 400, "yukseklik": 300})
            for _ in range(50):
                with urllib.request.urlopen(base + "/durum", timeout=1) as r:
                    status = json.loads(r.read())
                if status.get("goruntu") == "upload":
                    break
                time.sleep(0.1)
            self.assertEqual(status.get("goruntu"), "upload")
        finally:
            p.send_signal(signal.SIGTERM)
            _, err = p.communicate(timeout=10)
        self.assertEqual(p.returncode, 0, err)
        self.assertIn("no_profiles", err)


if __name__ == "__main__":
    unittest.main()
