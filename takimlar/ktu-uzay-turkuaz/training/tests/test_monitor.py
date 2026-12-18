"""Tests for the HDMI picture without a monitor. Run: python3 training/tests/test_monitor.py"""

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from gosterogret import monitor as M  # noqa: E402
from gosterogret.inspector import Result  # noqa: E402


def test_finds_connected_output():
    with tempfile.TemporaryDirectory() as root:
        assert M.connected_output(root) is None
        d = Path(root) / "card0-HDMI-A-1"
        d.mkdir()
        (d / "connector_id").write_text("41\n")
        (d / "status").write_text("disconnected\n")
        assert M.connected_output(root) is None
        (d / "status").write_text("connected\n")
        assert M.connected_output(root) == ("card0", 41)


def test_mode_choice():
    hd, i = (1920, 1080), M._INTERLACED
    modes = [(800, 600, 60, 0), (*hd, 60, i), (*hd, 50, 0), (*hd, 60, 0), (1366, 768, 60, 0)]
    assert [M.pick_mode(modes, choice=c) for c in range(3)] == [4, 3, 4]
    assert M.pick_mode(modes, (800, 600)) == 0 and M.pick_mode(modes, hd) == 3
    try:
        M.pick_mode([(*hd, 60, i)])
    except RuntimeError:
        return
    raise AssertionError("interlaced mode accepted")


def test_heat_only_on_the_defect():
    frame, amap = np.full((720, 1280, 3), 100, np.uint8), np.zeros((64, 64), np.float32)
    amap[:16, :16] = 10
    out = M.HeatBlend().draw(frame, 576, Result(9, True, amap, 0, 0), 5.0)
    y, x = (720 - 576) // 2, (1280 - 576) // 2          # corner of the inspected square
    assert out[y + 40, x + 40, 2] > out[y + 40, x + 40, 0] + 30 and (frame == 100).all()
    assert (out[y + 40, x - 5] == 100).all() and np.abs(out[500, 700].astype(int) - 100).max() <= 1
    assert (M.HeatBlend().draw(frame, 576, None, None) == frame).all()


def test_whole_picture_is_placed_on_screen():
    assert M.place((1280, 720), (1920, 1080)) == (0, 0, 1920, 1080)
    assert M.place((1280, 720), (1920, 1080), 0.05) == (96, 54, 1728, 972)
    assert M.place((1280, 720), (1024, 768)) == (0, 96, 1024, 576)


def test_output_failure_does_not_escape():
    class Broken:
        def __init__(self, *args):
            raise RuntimeError("no display")
    m = M.Monitor(lambda: None, output=Broken, find=lambda: ("card0", 41))
    time.sleep(0.1)
    assert m._thread.is_alive()
    m.close()
    assert not m._thread.is_alive()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
