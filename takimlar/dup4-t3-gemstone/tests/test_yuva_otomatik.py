"""Otomatik aday kalibrasyon dogrulanmis profilin uzerine yazmaz."""

import json
import sys
import unittest
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "gelistirme"))

import yuva_otomatik


class YuvaOtomatikTest(unittest.TestCase):
    def test_yasak_yol(self):
        self.assertTrue(yuva_otomatik.yasak("gelistirme/v24/veri/bagimsiz_oturum/kapak_acik_tam/T01.jpg"))
        self.assertTrue(yuva_otomatik.yasak("test-seti/ornek.jpg"))

    def test_yakin_kapak_etiketsiz_kalir(self):
        klasor = KOK / "gelistirme" / "v20" / "on-gorunum" / "referans" / "t17" / "yakin"
        yuvalar, _ = yuva_otomatik._c_grubu(klasor)
        self.assertIsNone(yuvalar["cover"]["manuel"])
        self.assertEqual(yuvalar["cover"]["kanit"]["neden"], "blender_etiket_yok")
        self.assertIsNotNone(yuvalar["washer"]["manuel"])

    def test_zayif_segman_isaretlenmez(self):
        klasor = KOK / "gelistirme" / "v20" / "on-gorunum" / "referans" / "t17" / "capraz15"
        yuvalar, _ = yuva_otomatik._c_grubu(klasor)
        self.assertIsNone(yuvalar["circlip"]["manuel"])
        self.assertEqual(yuvalar["circlip"]["kanit"]["neden"], "fark_esik_alti")
        self.assertGreaterEqual(yuvalar["washer"]["kanit"]["fark"]["ortalama"], 15.0)

    def test_k03_pul_esik_alti_kalir(self):
        yuvalar, _ = yuva_otomatik._k03()
        self.assertIsNone(yuvalar["washer"]["manuel"])
        self.assertEqual(yuvalar["washer"]["kanit"]["neden"], "fark_esik_alti")
        self.assertIsNotNone(yuvalar["circlip"]["manuel"])
        self.assertIsNotNone(yuvalar["cover"]["manuel"])

    def test_korunan_profil_yazilmaz(self):
        yedek = {yol: yol.read_bytes() for yol in yuva_otomatik.CIKTI.rglob("*") if yol.is_file()}
        self.addCleanup(lambda: [yol.write_bytes(icerik) for yol, icerik in yedek.items()])
        once = (KOK / "configs" / "sabit_roi_k03.json").read_bytes()
        rapor = yuva_otomatik.calistir()
        self.assertFalse(rapor["dogrulanmis"])
        self.assertEqual((KOK / "configs" / "sabit_roi_k03.json").read_bytes(), once)
        aday = json.loads((KOK / "gelistirme" / "kalibrasyon_aday" / "k03.json").read_text(encoding="utf-8"))
        self.assertFalse(aday["dogrulanmis"])
        self.assertIsNone(aday["yuvalar"]["washer"]["manuel"])


if __name__ == "__main__":
    unittest.main()
