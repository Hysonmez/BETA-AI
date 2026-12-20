import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from devregoz import kit
from devregoz.manifest import CLASSES

ROOT = Path(__file__).resolve().parents[1]
FULL = {c: 1 for c in CLASSES}


class KitTest(unittest.TestCase):
    def load(self, profiles):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "beklenen.json"
            p.write_text(json.dumps({"profiller": profiles}), encoding="utf-8")
            return kit.load_profiles(p, CLASSES)

    def test_profile_validation(self):
        self.assertEqual(self.load({"zybo": FULL})["zybo"]["usb_a"], 1)
        for bad in ({}, {"zybo": {"usb_a": 1}}, {"zybo": {**FULL, "usb_a": True}}, {"zybo": {**FULL, "usb_a": -1}},
                    {"zybo": {**FULL, "usb_a": 1.0}}, {"zybo": {**FULL, "kristal": 1}}):
            with self.subTest(bad=bad), self.assertRaises(kit.ProfileError):
                self.load(bad)

    def counter(self, **kw):
        return kit.LiveCounter(CLASSES, kit.load_profiles(ROOT / "model" / "beklenen.json", CLASSES), **kw)

    def test_every_board_is_recognised_also_with_errors(self):
        for name, exp in self.counter().expected.items():
            for change in (0, 1, -1):  # exact, one part too many, one part missing
                lc, c = self.counter(window_s=0.0), exp.copy()
                c[int(exp.argmax())] += change
                rows = lc.rows(lc.update(c))
                with self.subTest(board=name, change=change):
                    self.assertEqual(lc.board, name)
                    self.assertEqual(lc.score == 1.0, change == 0)
                    wrong = {0: set(), 1: {"fazla"}, -1: {"eksik"}}[change]
                    self.assertEqual({r["durum"] for r in rows} - {"ok"}, wrong)

    def test_unknown_or_empty_scene_counts_only(self):
        for counts in (np.zeros(len(CLASSES), int), np.full(len(CLASSES), 3)):
            lc = self.counter(window_s=0.0)
            rows = lc.rows(lc.update(counts))
            self.assertIsNone(lc.board)
            self.assertLess(lc.best[0], kit.MATCH_MIN)  # the page still shows the closest board
            self.assertEqual({r["durum"] for r in rows}, {"sayim"})

    def test_board_waits_for_window_and_follows_a_swap(self):
        lc = self.counter(window_s=1.0)
        zybo, o1 = lc.expected["zybo"], lc.expected["o1"]
        lc.update(zybo, 0.0)
        self.assertIsNone(lc.board)
        lc.update(zybo, 1.0)
        self.assertEqual(lc.board, "zybo")
        lc.update(o1, 5.0)  # frames older than the window no longer count
        self.assertEqual((len(lc.buf), lc.board), (1, "o1"))
        lc.reset()
        self.assertIsNone(lc.board)


if __name__ == "__main__":
    unittest.main()
