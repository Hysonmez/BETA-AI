"""Tests for the keyboard, the operator screen and the live commands; no camera, monitor or root needed.
Run: python3 training/tests/test_live.py"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import live  # noqa: E402
from gosterogret import keyboard as K  # noqa: E402
from gosterogret.inspector import EMPTY, READY, TEACHING, Result  # noqa: E402
from gosterogret.screen import Screen  # noqa: E402


def events(*keys):
    return b"".join(K._EVENT.pack(0, 0, kind, code, value) for kind, code, value in keys)


def test_usb_keys():
    press = events((4, 4, 458796), (1, 57, 1), (0, 0, 0), (1, 57, 2), (1, 57, 2), (1, 57, 0))    # held: repeats
    assert K.decode(press) == (["teach"], False)
    assert K.decode(events((1, 28, 1), (1, 103, 1), (1, 108, 1), (1, 1, 1), (1, 99, 1)))[0] \
        == ["finish", "more", "less", "quit"]
    commands, ctrl = K.decode(events((1, 29, 1)))
    assert commands == [] and K.decode(events((1, 46, 1), (1, 29, 0)), ctrl) == (["interrupt"], False)


def test_terminal_keys():
    assert K.decode_text(" T\n\x1b[A\x1b[B\x1b[CxR") == ["teach", "teach", "finish", "more", "less", "reset"]
    assert K.decode_text("\x1b") == ["quit"]


def inspector(state, n=0, threshold=None):
    return SimpleNamespace(state=state, n_taught=n, threshold=threshold, cfg=SimpleNamespace(calib_images=5),
                           bank=[])


def test_refused_keys():
    assert live.refuses(inspector(TEACHING, 9), "finish") and not live.refuses(inspector(TEACHING, 10), "finish")
    assert live.refuses(inspector(READY, 12), "teach") and live.refuses(inspector(TEACHING, 1), "camera")
    assert not live.refuses(inspector(EMPTY), "camera")
    assert live.handle(inspector(READY, 12, 1.0), None, "finish", None)[1] is False      # keeps the threshold


def test_second_press_confirms():
    app = live.Live(SimpleNamespace(crop=0.8), [])
    app.insp = inspector(READY, 12, 1.0)
    app.command("quit", None)
    assert not app.stop and not app.ok
    app.command("heat", None)
    app.command("quit", None)
    assert app.stop and not app.heat_on


def test_every_screen_draws():
    view = np.full((576, 576, 3), 90, np.uint8)
    for size in ((1366, 768), (1920, 1080), (1024, 768), (1280, 720)):
        screen = Screen(lambda: view)
        screen.update(title="HAZIRLANIYOR")
        assert screen.draw(size).shape == (size[1], size[0], 3)
        for insp, defect in ((inspector(EMPTY), None), (inspector(TEACHING, 4), None), (inspector(TEACHING, 20), None),
                             (inspector(READY, 20, 1.0), False), (inspector(READY, 20, 1.0), True)):
            ready = defect is not None
            result = Result(1.2, defect, np.random.default_rng(0).random((40, 40)).astype(np.float32), 45, 150)
            screen.update(**live.describe(insp, defect), result=result if ready else None, score=1.2 if ready else None,
                          threshold=insp.threshold, taught=insp.n_taught, need=10)
            out = screen.draw(size)
            assert out.any()
        blank = Screen(lambda: None)
        blank.update(title="KAMERA YOK", kind="error")
        assert blank.draw(size).any()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
