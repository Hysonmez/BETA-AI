"""Board and PC helper scripts: benchmark list, H01, client checks, summaries, U05/U06."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
from helpers import make_testset, write_jpeg

from devregoz import camera, stream

TEAM = Path(__file__).resolve().parents[1]


def load(rel: str):
    sys.path.insert(0, str(TEAM / "training"))
    spec = importlib.util.spec_from_file_location(Path(rel).stem, TEAM / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_bench_list_is_balanced_deterministic_and_repeats(self):
        d = self.t / "img"
        for i, b in enumerate(["uno"] * 6 + ["zybo"] * 3 + ["yok"] * 3):
            write_jpeg(d / f"s03_{b}_{i:04d}.jpg", 32, 10 * i)
        mod = load("scripts/bench_liste.py")
        files = sorted(d.iterdir())
        got = [p.name.split("_")[1] for p in mod.balanced(files, 6)]
        self.assertEqual(sorted(got), ["uno", "uno", "yok", "yok", "zybo", "zybo"])
        self.assertEqual(mod.balanced(files, 6), mod.balanced(files[::-1], 6))
        out = self.t / "l.txt"
        args = ["--goruntu", str(d), "--n", "20", "--cikti", str(out)]
        self.assertEqual(mod.main(args), 1)
        self.assertEqual(mod.main([*args, "--tekrarla"]), 0)
        lines = out.read_text().splitlines()
        self.assertEqual((len(lines), len(set(lines))), (20, 12))

    def test_h01_verdict(self):
        v = load("scripts/kamera_test.py").verdict
        info = camera.CameraInfo(opens=1, fourcc="MJPG")
        self.assertTrue(v(1710, 60, info)["pass"])
        self.assertFalse(v(1709, 60, info)["pass"])
        info.read_errors = 1
        self.assertFalse(v(1800, 60, info)["pass"])
        self.assertFalse(v(1800, 60, camera.CameraInfo(opens=1, fourcc="YUYV"))["pass"])

    def test_observe_summary(self):
        s = load("scripts/olcum_ozet.py").summarize

        def rows(n, fps=20, boxes=0, rss=1000, grow=0.0):
            return [{"t_s": str(i), "seq": str(30 * i), "islenen_kare": str(fps * i), "atlanan_kare": str(10 * i),
                     "kutulu_kare": str(boxes * i), "rss_kib": str(rss + grow * i), "cpu_pct": "50",
                     "temps_mC": "cpu:51000;gpu:49000", "error": ""} for i in range(1, n + 1)]

        r = s(rows(60), "B02")
        self.assertEqual((r["pass"], r["islenen_fps"], r["kamera_fps"], r["sicaklik_maks_c"]), (True, 20, 30, 51.0))
        self.assertAlmostEqual(r["atlanma_orani"], 1 / 3)
        self.assertFalse(s(rows(60, fps=14), "B02")["pass"])
        self.assertTrue(s(rows(600), "B05")["pass"])
        self.assertFalse(s(rows(600, grow=1.0), "B05")["pass"])
        self.assertFalse(s(rows(100), "B05")["pass"])
        self.assertTrue(s(rows(60, boxes=1), "H04")["pass"])
        self.assertFalse(s(rows(60, boxes=2), "H04")["pass"])
        unmeasured = [{**x, "kutulu_kare": ""} for x in rows(60)]
        self.assertIsNone(s(unmeasured, "H04")["kutulu_kare_orani"])
        self.assertFalse(s(unmeasured, "H04")["pass"])
        self.assertFalse(s([], "B02")["pass"])

    def test_client_transitions_and_upload(self):
        mod = load("scripts/goruntu_istemci.py")
        rows = [(0, "streaming", 3), (1, "lost", 0), (2, "reopening", 0), (4, "streaming", 2)]
        self.assertEqual(mod.transitions(rows), ([(1, 4)], 0))
        self.assertEqual(mod.transitions([(0, "lost", 2)]), ([(0, None)], 1))
        hub = stream.Hub(["zybo"])
        state = {"seq": 1}

        def on_image(data):
            if data.startswith(b"not"):
                raise ValueError("bad")
            state["seq"] += 1
            hub.publish(b"x", {"goruntu": "upload", "seq": state["seq"]})
            return 8, 8

        hub.on_image = on_image
        hub.publish(b"x", {"goruntu": "a.jpg", "seq": 1})
        srv = stream.serve(hub, "127.0.0.1", 0)
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}"
            img = self.t / "a.jpg"
            img.write_bytes(b"good")
            self.assertEqual(mod.main(["yukle", "--url", url, "--jpeg", str(img), "--png", str(img)]), 0)
            self.assertEqual(mod.main(["bekle", "--url", url, "--ad", "yok.jpg", "--saniye", "0.3"]), 1)
            t = threading.Timer(0.3, hub.publish, (b"x", {"goruntu": "yeni.jpg", "seq": 10}))
            t.start()
            self.assertEqual(mod.main(["bekle", "--url", url, "--ad", "yeni.jpg", "--saniye", "5"]), 0)
            hub.on_image = None  # camera mode: uploads are refused, so the check must fail
            self.assertEqual(mod.main(["yukle", "--url", url, "--jpeg", str(img), "--png", str(img)]), 1)
        finally:
            srv.shutdown()
            srv.server_close()


    def test_u05_pairs(self):
        mod = load("training/model_kiyas.py")
        box = [10, 10, 110, 110]
        a = {"x": np.array([[*box, 0.90, 1], [*box, 0.405, 2]], float)}
        b = {"x": np.array([[*box, 0.89, 1], [*box, 0.395, 2]], float)}  # second pair straddles the threshold
        r = mod.u05(a, b, 0.40)
        self.assertEqual((r["pass"], r["eslesen"], r["eslesmeyen"]), (True, 2, 0))
        self.assertFalse(mod.u05(a, {"x": b["x"][:1]}, 0.40)["pass"])
        self.assertFalse(mod.u05({"x": b["x"][:1]}, b | {"x": np.array([[*box, 0.8, 1]], float)}, 0.40)["pass"])
        self.assertFalse(mod.u05(a, {"x": b["x"] + [5, 5, 5, 5, 0, 0]}, 0.40)["pass"])
        none = {"x": np.zeros((0, 6))}
        self.assertFalse(mod.u05(none, none, 0.40)["pass"])

    def test_u06_and_threshold(self):
        root = make_testset(self.t / "s02", [("s02_zybo_0001", ["1 0.5 0.5 0.2 0.2"]), ("s02_yok_0002", [])])
        good = [288, 288, 432, 432]

        def write(name, dets):
            p = self.t / name
            p.write_text("".join(json.dumps({"image": f"{k}.jpg", "dets": v}) + "\n" for k, v in dets.items()))
            return str(p)

        fp32 = write("a.jsonl", {"s02_zybo_0001": [[*good, 0.62, 1]], "s02_yok_0002": [[0, 0, 50, 50, 0.33, 1]]})
        lost = write("b.jsonl", {"s02_zybo_0001": [], "s02_yok_0002": []})
        run = [sys.executable, str(TEAM / "training/model_kiyas.py")]
        ok = subprocess.run([*run, "u06", "--test-seti", str(root), "--a", fp32, "--b", fp32], capture_output=True)
        bad = subprocess.run([*run, "u06", "--test-seti", str(root), "--a", fp32, "--b", lost], capture_output=True)
        self.assertEqual((ok.returncode, bad.returncode), (0, 1), ok.stderr)
        r = subprocess.run([*run, "esik", "--test-seti", str(root), "--tahmin", fp32], capture_output=True, text=True)
        self.assertEqual(json.loads(r.stdout)["secilen"]["esik"], 0.6, r.stderr)  # highest threshold below 0.62


if __name__ == "__main__":
    unittest.main()
