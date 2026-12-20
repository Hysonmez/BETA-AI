"""k03 kalibrasyonu karar yoluna baglanir. Uretim recetesi kod uretmez."""

import sys
import unittest
from pathlib import Path

import cv2

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from app import KararBaglanti
from evaluation.test_recetesi import test_recetesi
from vision.adapter import uyarla
from vision.modul import GorselModul

MODEL = KOK / "gelistirme" / "v21" / "kosu" / "v21_best.onnx"
KARELER = KOK / "gelistirme" / "v21" / "sabit-roi" / "tutulan"


def _kararlar(recete, adlar, oturum):
    modul = GorselModul(model=str(MODEL))
    bag = KararBaglanti(recete)
    sonuc = []
    for sira, ad in enumerate(adlar):
        yol = KARELER / ad
        goruntu = cv2.imread(str(yol))
        cerceve = {
            "session_id": oturum,
            "frame_id": yol.stem,
            "timestamp_ms": (sira + 1) * 1000,
            "event_type": "OBSERVE",
            "image": {"path": str(yol), "width": int(goruntu.shape[1]), "height": int(goruntu.shape[0])},
        }
        satir = modul.gozlem(cerceve, goruntu)
        gozlem = uyarla(
            satir,
            decision_point_id="T{0:02d}".format(sira + 1),
            source="representative",
            image=cerceve["image"],
            session_id=oturum,
            event_type="OBSERVE",
            timestamp_ms=cerceve["timestamp_ms"],
            frame_id=yol.stem,
        )
        sonuc.append((modul.son_yuva, bag.karar(gozlem)))
    return sonuc


class K03KararTest(unittest.TestCase):
    def test_t02_e01_ve_e03_birlikte(self):
        kayit = _kararlar(test_recetesi(), ["k03_eksik_pul_T01.jpg", "k03_eksik_pul_T02.jpg"], "k03-test")
        yuva, karar = kayit[-1]
        self.assertEqual(yuva.get("profil"), "sabit-roi-k03")
        self.assertEqual(karar["error_codes"], ["E01", "E03"])
        durum = {p["part_id"]: p["assembly_state"] for p in karar["parts"]}
        self.assertEqual(durum["washer_1"], "MISSING")
        self.assertEqual(durum["circlip_1"], "FULL")

    def test_uretim_recetesi_kod_yazmaz(self):
        import json
        recete = json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))
        kayit = _kararlar(recete, ["k03_eksik_pul_T01.jpg", "k03_eksik_pul_T02.jpg"], "k03-uretim")
        self.assertEqual(kayit[-1][1]["error_codes"], [])
        self.assertEqual(recete["verification"]["status"], "UNVERIFIED")

    def test_kamera_kimligi_yoksa_k03_uygulanmaz(self):
        from vision.profil_sec import sec
        self.assertIsNone(sec("T01"))


if __name__ == "__main__":
    unittest.main()
