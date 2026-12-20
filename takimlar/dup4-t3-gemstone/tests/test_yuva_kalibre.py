"""Aday kalibrasyon araci dogrulanmis profilin uzerine yazmaz."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
PY = sys.executable
ARAC = KOK / "gelistirme" / "yuva_kalibre.py"


class YuvaKalibreTest(unittest.TestCase):
    def test_bagimsiz_goruntu_reddedilir(self):
        bagimsiz = KOK / "gelistirme" / "v24" / "veri" / "bagimsiz_oturum"
        if not bagimsiz.is_dir():
            self.skipTest("v24 bagimsiz kareleri yerel arsivdedir, depoya girmez")
        yasak = next(bagimsiz.rglob("T01.jpg"))
        with tempfile.TemporaryDirectory() as klasor:
            cikti = Path(klasor) / "aday.json"
            sonuc = subprocess.run(
                [PY, str(ARAC), "--goruntu", str(yasak), "--kamera", "deneme", "--cikti", str(cikti),
                 "--washer", "10", "10", "40", "40"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(sonuc.returncode, 0)
            self.assertFalse(cikti.exists())

    def test_varsayilan_profil_yazilmaz(self):
        kaynak = KOK / "gelistirme" / "v20" / "on-gorunum" / "referans" / "t73" / "capraz15" / "dolu.jpg"
        sonuc = subprocess.run(
            [PY, str(ARAC), "--goruntu", str(kaynak), "--kamera", "deneme",
             "--cikti", str(KOK / "configs" / "yuva_kalibrasyon.json")],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(sonuc.returncode, 0)

    def test_aday_dogrulanmamis_kalir(self):
        kaynak = KOK / "gelistirme" / "v20" / "on-gorunum" / "referans" / "t73" / "capraz15" / "dolu.jpg"
        with tempfile.TemporaryDirectory() as klasor:
            cikti = Path(klasor) / "aday.json"
            sonuc = subprocess.run(
                [PY, str(ARAC), "--goruntu", str(kaynak), "--kamera", "c01", "--cikti", str(cikti),
                 "--washer", "259", "274", "114", "114", "--circlip", "286", "272", "75", "75"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(sonuc.returncode, 0, sonuc.stderr)
            import json
            kayit = json.loads(cikti.read_text(encoding="utf-8"))
            self.assertFalse(kayit["dogrulanmis"])
            self.assertEqual(kayit["yuvalar"]["washer"]["manuel"], [259, 274, 114, 114])


if __name__ == "__main__":
    unittest.main()
