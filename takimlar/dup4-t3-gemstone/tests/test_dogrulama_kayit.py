"""Insan dogrulamasi bitmeden expected.json yazilmaz."""

import json
import sys
import unittest
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from dogrulama_kayit import _kare_tamam, kayit_oku, oturumlar, referanslar, tamamla


class DogrulamaKayitTest(unittest.TestCase):
    def test_uc_oturum_on_uc_kare(self):
        kayit = oturumlar()
        self.assertEqual(len(kayit), 3)
        self.assertEqual(sum(len(o["kareler"]) for o in kayit), 13)

    def test_eksik_insan_kaydi_expected_yazmaz(self):
        """Eksik kayıt expected yazmaz. Tam insan kaydı model tahmini değildir."""
        self.assertFalse(_kare_tamam(None))
        self.assertFalse(_kare_tamam({"kaynak": "model", "error_codes": []}))
        kayitlar = kayit_oku().get("kareler") or {}
        eksik = []
        for oturum in oturumlar():
            for dosya in oturum["kareler"]:
                if not _kare_tamam(kayitlar.get("{0}/{1}".format(oturum["klasor"], dosya))):
                    eksik.append("{0}/{1}".format(oturum["klasor"], dosya))
        sonuc = tamamla()
        if eksik:
            self.assertFalse(sonuc["ok"])
            self.assertEqual(sonuc["neden"], "insan_dogrulamasi_eksik")
            for oturum in oturumlar():
                self.assertFalse((KOK / "gelistirme" / "karar-testi" / oturum["klasor"] / "expected.json").exists())
            return
        self.assertTrue(sonuc["ok"])
        for oturum in oturumlar():
            yol = KOK / "gelistirme" / "karar-testi" / oturum["klasor"] / "expected.json"
            expected = json.loads(yol.read_text(encoding="utf-8"))
            self.assertEqual(expected.get("role"), "evaluation_only")
            noktalar = expected.get("decision_points") or []
            self.assertEqual(len(noktalar), len(oturum["kareler"]))
            for nokta, dosya in zip(noktalar, oturum["kareler"]):
                kayit = kayitlar["{0}/{1}".format(oturum["klasor"], dosya)]
                self.assertEqual(nokta.get("frame_id"), dosya)
                self.assertEqual(nokta.get("error_codes"), kayit.get("error_codes"))
                self.assertIs(kayit.get("model_tahmini_kullanildi"), False)

    def test_referans_listesi_test_icermez(self):
        yollar = referanslar()
        self.assertTrue(yollar)
        birlesik = " ".join(yollar).lower()
        self.assertNotIn("test-seti", birlesik)
        self.assertNotIn("bagimsiz", birlesik)
        self.assertNotIn("v24", birlesik)


if __name__ == "__main__":
    unittest.main()
