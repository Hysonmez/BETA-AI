"""Kamera profili yalniz eslesen kameraya baglanir."""

import json
import unittest
from pathlib import Path

import sys

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from vision.profil_sec import sec


class ProfilSecTest(unittest.TestCase):
    def test_c01_kendi_profilini_alir(self):
        profil = sec("c01_dogru_montaj_s73_T01")
        self.assertIsNotNone(profil)
        self.assertEqual(profil["secim_kamera"], "c01")
        self.assertNotEqual(profil.get("profil"), "sabit-roi-k03")
        self.assertTrue(profil["yuvalar"]["washer"].get("manuel"))
        kaynak = json.loads((KOK / "gelistirme" / "v20" / "on-gorunum" / "profiller" / "c01.json").read_text(encoding="utf-8"))
        self.assertEqual(profil.get("hizalama"), kaynak.get("hizalama"))

    def test_k03_kendi_profilini_alir(self):
        profil = sec("k03_eksik_pul_T02")
        self.assertIsNotNone(profil)
        self.assertEqual(profil["secim_kamera"], "k03")
        self.assertEqual(profil.get("profil"), "sabit-roi-k03")
        self.assertTrue(profil.get("yuvalar", {}).get("washer", {}).get("manuel"))

    def test_kamera_numarasi_yoksa_profil_yok(self):
        self.assertIsNone(sec("T01"))
        self.assertIsNone(sec("kapak_acik_tam"))

    def test_klasor_kamerasi_kendi_profilini_alir(self):
        yol = str(KOK / "gelistirme" / "v26-senaryo" / "yanlis_konum" / "c02" / "T01.jpg")
        profil = sec("T01", yol)
        self.assertIsNotNone(profil)
        self.assertEqual(profil["secim_kamera"], "c02")
        self.assertNotEqual(profil.get("profil"), "sabit-roi-k03")
        self.assertIsNone(profil.get("referans_bos_pul"))
        self.assertIsNone(sec("T01", str(KOK / "gelistirme" / "v26-senaryo" / "yanlis_konum" / "T01.jpg")))
        tohumlu = sec("c02_pul_duzeltme_s17_T06")
        self.assertIsNotNone(tohumlu.get("referans_bos_pul"))

    def test_metadata_kamerayi_secer(self):
        profil = sec("T01", kamera="k03")
        self.assertIsNotNone(profil)
        self.assertEqual(profil.get("profil"), "sabit-roi-k03")
        self.assertIsNone(sec("T01", kamera=""))

    def test_varsayilan_profil_bos_kalir(self):
        kayit = json.loads((KOK / "configs" / "yuva_kalibrasyon.json").read_text(encoding="utf-8"))
        self.assertIsNone(kayit["yuvalar"]["washer"]["manuel"])
        self.assertFalse(kayit["dogrulanmis"])

    def test_uretim_recetesi_kapali(self):
        recete = json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))
        self.assertEqual(recete["verification"]["status"], "UNVERIFIED")
        self.assertEqual(recete["dependencies"], [])
        self.assertFalse(recete["production_plan_allowed"])


if __name__ == "__main__":
    unittest.main()
