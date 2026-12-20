"""Kontrollü algı girdisi → Observation → karar → kurtarma.

YOLO çalışmaz. Görsel doğruluk ve fiziksel başarı ölçülmez.
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from app import KararBaglanti
from evaluation.test_recetesi import kontrollu_kapi
from recovery.recover import kurtar
from recovery.verify import dogrula_plani
from vision.adapter import kutuyu_cevir, uyarla

PARTS = ["shaft_1", "bearing_1", "washer_1", "circlip_1", "cover_1"]


def rows(missing=None, unknown=None, bad_box=None):
    out = []
    for i, part in enumerate(PARTS):
        if part == unknown:
            continue
        item = dict(part_id=part, visibility="VISIBLE",
                    bbox=[10 + 40 * i, 20, 35 + 40 * i, 50], confidence=0.9)
        if part == missing:
            item.update(bbox=None, confidence=None, yuva="bos")
        if part == bad_box:
            item.update(bbox=[1, 2, float("nan"), 4], yuva="bos")
        out.append(item)
    return out


def observation(data, n):
    return uyarla(data, decision_point_id="T{0:02d}".format(n), source="representative",
                  image={"width": 320, "height": 320}, session_id="e2e_bes",
                  event_type="OBSERVE", timestamp_ms=n * 1000, frame_id="F{0:02d}".format(n))


def decisions(data, recipe=None):
    bag = KararBaglanti(recipe or kontrollu_kapi(sira=True, bag=True))
    a = bag.karar(observation(data, 1))
    b = bag.karar(observation(data, 2))
    return a, b


def states(decision):
    return {p["part_id"]: p["assembly_state"] for p in decision["parts"]}


class BesParcaE2E(unittest.TestCase):
    def test_all_five_full(self):
        a, b = decisions(rows())
        self.assertEqual(set(states(a).values()), {"UNKNOWN"})
        self.assertEqual(set(states(b).values()), {"FULL"})
        self.assertEqual(b["error_codes"], [])

    def test_missing_visible_seat(self):
        for part in ("washer_1", "circlip_1"):
            with self.subTest(part=part):
                a, b = decisions(rows(missing=part))
                self.assertEqual(states(a)[part], "UNKNOWN")
                self.assertEqual(states(b)[part], "MISSING")
                self.assertIn("E01", b["error_codes"])
                self.assertTrue(all(s == "FULL" for p, s in states(b).items() if p != part))
                recete = kontrollu_kapi(sira=True, bag=True)
                plan = kurtar(recete, b, ortam="test", plan_id="plan_" + part)
                self.assertTrue(plan.mesaj and plan.mesaj["status"] == "PLAN_FOUND")
                verify = dogrula_plani(recete, plan.mesaj, [], b, ortam="test")
                self.assertIs(verify.gercek_basari, False)
                self.assertTrue(verify.mesaj is None or verify.mesaj["result"] == "UNVERIFIED")

    def test_no_detection_remains_unknown(self):
        for part in PARTS:
            with self.subTest(part=part):
                _, b = decisions(rows(unknown=part))
                self.assertEqual(states(b)[part], "UNKNOWN")
                self.assertFalse(any(f["part_id"] == part for f in b["findings"]))

    def test_invalid_box_never_proves_empty(self):
        for part in ("washer_1", "circlip_1"):
            with self.subTest(part=part):
                _, b = decisions(rows(bad_box=part))
                self.assertEqual(states(b)[part], "UNKNOWN")
                self.assertNotIn("E01", b["error_codes"])

    def test_invalid_box_rejected(self):
        for box in ([0, 0, float("inf"), 4], [0, 0, float("nan"), 4], [0, 0, 0, 1], [True, 0, 4, 5]):
            with self.subTest(box=box):
                self.assertIsNone(kutuyu_cevir(box))

    def test_invalid_part_id_type_skipped(self):
        data = rows()
        data.append(dict(part_id=["washer_1"], visibility="VISIBLE", bbox=None, confidence=None, yuva="bos"))
        _, b = decisions(data)
        self.assertEqual(states(b)["washer_1"], "FULL")
        self.assertEqual(b["error_codes"], [])

    def test_production_recipe_stays_unverified(self):
        recipe = json.loads((ROOT / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))
        _, b = decisions(rows(missing="washer_1"), recipe)
        self.assertEqual(b["error_codes"], [])
        self.assertEqual(b["risk"], "UNVERIFIED")


if __name__ == "__main__":
    unittest.main()
