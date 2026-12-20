"""Iki karede ayni eksik parca tek basina E03 degildir."""

import sys
import unittest
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import KararBaglanti
from evaluation.test_recetesi import test_recetesi


def _parca(kimlik, sinif, ad, bolge, kutu):
    return {
        "part_id": kimlik,
        "region_id": bolge,
        "class_id": sinif,
        "class_name": ad,
        "bbox": kutu,
        "confidence": None if kutu is None else 0.9,
        "visibility": "VISIBLE",
        "gap_mm": None,
        "evidence_id": "ev_" + kimlik,
    }


def _gozlem(nokta, zaman, circlip_kutu):
    return {
        "schema_version": "1.3.0",
        "session_id": "e03-sira",
        "decision_point_id": nokta,
        "frame_id": nokta,
        "timestamp_ms": zaman,
        "source": "representative",
        "event_type": "OBSERVE",
        "image": {"width": 640, "height": 640},
        "parts": [
            _parca("shaft_1", 0, "shaft", "shaft_seat", [10, 10, 20, 40]),
            _parca("bearing_1", 1, "bearing", "bearing_seat", [20, 20, 30, 30]),
            _parca("washer_1", 2, "washer", "washer_seat", None),
            _parca("circlip_1", 3, "circlip", "circlip_seat", circlip_kutu),
            _parca("cover_1", 4, "cover", "cover_seat", None),
        ],
    }


class E03SiraTest(unittest.TestCase):
    def test_iki_eksik_pul_segman_yokken_e03_yazmaz(self):
        bag = KararBaglanti(test_recetesi())
        bag.karar(_gozlem("T01", 1000, None))
        karar = bag.karar(_gozlem("T02", 2000, None))
        self.assertNotIn("E03", karar["error_codes"])

    def test_segman_dolu_pul_yoksa_temsil_e03_yazar(self):
        bag = KararBaglanti(test_recetesi())
        kutu = [30, 30, 20, 20]
        bag.karar(_gozlem("T01", 1000, kutu))
        karar = bag.karar(_gozlem("T02", 2000, kutu))
        self.assertIn("E01", karar["error_codes"])
        self.assertIn("E03", karar["error_codes"])


if __name__ == "__main__":
    unittest.main()
