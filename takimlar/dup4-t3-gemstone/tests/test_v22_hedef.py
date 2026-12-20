"""V22 hedef adayi urun yoluna ve uretim recetesine yazilmaz."""

import json
import unittest
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]


class V22HedefTest(unittest.TestCase):
    def test_urun_secimi_v21(self):
        secim = json.loads((KOK / "configs" / "gelistirme_model.json").read_text(encoding="utf-8"))
        self.assertEqual(secim["aktif"], "v21")
        self.assertNotIn("v22", secim["modeller"])

    def test_uretim_recetesi_kapali(self):
        recete = json.loads((KOK / "configs" / "assembly_recipe.json").read_text(encoding="utf-8"))
        self.assertEqual(recete["verification"]["status"], "UNVERIFIED")
        self.assertFalse(recete["production_plan_allowed"])
        self.assertEqual(recete["dependencies"], [])
        self.assertEqual(recete["sequence"]["part_ids"], [])

    def test_v21_agirlik_duruyor(self):
        self.assertTrue((KOK / "gelistirme" / "v21" / "kosu" / "v21_best.onnx").is_file())

    def test_eski_v22_duruyor(self):
        if not (KOK / "gelistirme" / "v22").is_dir():
            self.skipTest("eski V22 yerel arsivdedir, depoya girmez")
        self.assertTrue((KOK / "gelistirme" / "v22" / "kosu" / "v22_best.onnx").is_file())

    def test_hedef_set_test_icermez(self):
        ozet = KOK / "gelistirme" / "v22-hedef" / "ozet.json"
        if not ozet.is_file():
            self.skipTest("hedef set yok")
        kayit = json.loads(ozet.read_text(encoding="utf-8"))
        self.assertTrue(kayit["test_disarida"])
        self.assertTrue(kayit["bagimsiz_disarida"])
        self.assertTrue(kayit["v24_nihai_disarida"])
        self.assertEqual(kayit["imgsz"], 320)

    def test_paket_test_yolu_icermez(self):
        paket = KOK / "gelistirme" / "v22-hedef" / "paket.json"
        if not paket.is_file():
            self.skipTest("paket yok")
        kayit = json.loads(paket.read_text(encoding="utf-8"))
        self.assertTrue(kayit["test_disarida"])
        self.assertTrue(kayit["bagimsiz_disarida"])
        self.assertTrue(kayit["v24_nihai_disarida"])
        self.assertEqual(kayit["imgsz"], 320)
        self.assertEqual(kayit["train_gorsel"], 680)
        self.assertEqual(kayit["val_gorsel"], 80)
        for dosya in kayit["dosyalar"]:
            yol = dosya["yol"].lower()
            self.assertNotIn("test-seti", yol)
            self.assertNotIn("bagimsiz", yol)
            self.assertNotIn("v24", yol)


if __name__ == "__main__":
    unittest.main()
