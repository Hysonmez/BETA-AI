"""Kadraj disi kontrol noktasi sikistirilmaz ve govde uyusmazligi sayilmaz."""

import json
import sys
import unittest
from pathlib import Path

import cv2

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from vision.profil_sec import sec
from vision.yuva import _kontrol_kadraj_disi, degerlendir


class KontrolKadrajTest(unittest.TestCase):
    def test_c01_kontrol_sikistirilmadi(self):
        profil = json.loads((KOK / "gelistirme" / "v20" / "on-gorunum" / "profiller" / "c01.json").read_text(encoding="utf-8"))
        self.assertEqual(profil["kontrol_merkez"], [204.95, 721.8])
        goruntu = cv2.imread(str(KOK / "gelistirme" / "v20" / "on-gorunum" / "referans" / "t17" / "capraz15" / "dolu.jpg"))
        self.assertEqual(goruntu.shape[0], 640)
        self.assertEqual(goruntu.shape[1], 640)
        self.assertTrue(_kontrol_kadraj_disi(goruntu, profil))

    def test_kadraj_disi_govde_uyusmazligi_yazmaz(self):
        profil = sec("c01_eksik_pul_s17_T04")
        yol = KOK / "gelistirme" / "v20" / "on-gorunum" / "gelistirme" / "images" / "c01_eksik_pul_s17_T04.jpg"
        goruntu = cv2.imread(str(yol))
        rapor = degerlendir(goruntu, [], profil)
        gerekce = rapor["yuvalar"]["washer"]["gerekce"]
        self.assertNotIn("Referans govdesi hedef goruntuyle eslesmiyor", gerekce)
        self.assertEqual(profil["kontrol_merkez"][1], 721.8)

    def test_eksik_segman_pulu_bos_yazmaz(self):
        from vision.runtime import tespit
        from vision.modul import GorselModul

        modul = GorselModul(model=str(KOK / "gelistirme" / "v21" / "kosu" / "v21_best.onnx"))
        yol = KOK / "gelistirme" / "v20" / "on-gorunum" / "gelistirme" / "images" / "c01_eksik_segman_s17_T06.jpg"
        if not yol.is_file():
            yol = KOK / "gelistirme" / "v20" / "on-gorunum" / "referans" / "t17" / "capraz15" / "bos_segman.jpg"
        goruntu = cv2.imread(str(yol))
        profil = sec("c01_eksik_segman_s17_T06")
        rapor = degerlendir(goruntu, tespit(modul.oturum(), goruntu, 0.5), profil)
        self.assertNotEqual(rapor["yuvalar"]["washer"]["durum"], "bos")

    def test_ortulu_yuva_pul_bos_yazmaz(self):
        from vision.runtime import tespit
        from vision.modul import GorselModul

        modul = GorselModul(model=str(KOK / "gelistirme" / "v21" / "kosu" / "v21_best.onnx"))
        yol = KOK / "gelistirme" / "v20" / "on-gorunum" / "referans" / "t17" / "capraz15" / "kapak_kapali.jpg"
        goruntu = cv2.imread(str(yol))
        profil = sec("c01_ortulu_s17")
        rapor = degerlendir(goruntu, tespit(modul.oturum(), goruntu, 0.5), profil)
        self.assertNotEqual(rapor["yuvalar"]["washer"]["durum"], "bos")
        self.assertNotEqual(rapor["yuvalar"]["circlip"]["durum"], "bos")


if __name__ == "__main__":
    unittest.main()
