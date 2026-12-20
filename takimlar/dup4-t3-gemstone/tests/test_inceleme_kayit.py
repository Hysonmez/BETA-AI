"""Inceleme kuyrugu eski insan kaydini ve expected.json dosyasini degistirmez."""

import hashlib
import json
import sys
import unittest
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "gelistirme"))

from inceleme_kayit import onceki_etiketler, oncelik_oturumlar, oturumlar, parca_referans, tamamla
from oncelik_inceleme import liste_uret


def _sha(yol):
    return hashlib.sha256(yol.read_bytes()).hexdigest()


class IncelemeKayitTest(unittest.TestCase):
    def test_eski_kayit_korunur(self):
        kayit = KOK / "gelistirme" / "dogrulama" / "kayit.json"
        expected = KOK / "gelistirme" / "karar-testi" / "session_k03_eksik_pul" / "expected.json"
        once = (_sha(kayit), _sha(expected))
        self.assertTrue(oturumlar())
        sonuc = tamamla()
        self.assertFalse(sonuc["ok"])
        self.assertEqual(sonuc["neden"], "insan_dogrulamasi_eksik")
        self.assertEqual((_sha(kayit), _sha(expected)), once)
        self.assertFalse((KOK / "gelistirme" / "karar-inceleme" / "yeniden_k03_eksik_pul" / "expected.json").exists())

    def test_kuyruk_319_kalir(self):
        tam = oturumlar()
        self.assertEqual(len(tam), 51)
        self.assertEqual(sum(len(o["kareler"]) for o in tam), 319)
        self.assertEqual(tam[0]["klasor"], "yeniden_k03_eksik_pul")

    def test_oncelik_sahne_kaydindan(self):
        paket = liste_uret()
        self.assertEqual(paket["kuyruk_kare"], 319)
        self.assertFalse(paket["resmi_bagimsiz_test"])
        self.assertFalse(paket["model_tahmini_kullanildi"])
        self.assertEqual(paket["oturumlar"][0]["klasor"], "yeniden_k03_eksik_pul")
        self.assertEqual(paket["oturumlar"][0]["kareler"], ["T01.jpg", "T02.jpg", "T03.jpg", "T04.jpg"])
        nedenler = [o["neden"] for o in paket["oturumlar"]]
        for gerekli in (
            "dogru_montaj",
            "eksik_pul",
            "eksik_segman",
            "yanlis_konum",
            "yanlis_sira",
            "erken_kapatma",
            "basarisiz_duzeltme",
        ):
            self.assertIn(gerekli, nedenler)
        self.assertTrue(any(n.startswith("basarili_duzeltme") for n in nedenler))
        tam = {o["klasor"]: o["kareler"] for o in oturumlar()}
        for oturum in paket["oturumlar"]:
            self.assertEqual(oturum["kareler"], tam[oturum["klasor"]])
        self.assertEqual(paket["oturumlar"][2]["klasor"], "s_eksik_pul_c03_t17")

    def test_onceki_etiket_kopyalanmaz(self):
        onceki = onceki_etiketler()
        self.assertEqual(onceki["yeniden_k03_eksik_pul/T01.jpg"]["pul"], "var")
        kayit = KOK / "gelistirme" / "dogrulama" / "inceleme_kayit.json"
        if kayit.is_file():
            yeni = json.loads(kayit.read_text(encoding="utf-8")).get("kareler") or {}
            self.assertNotIn("yeniden_k03_eksik_pul/T01.jpg", yeni)

    def test_parca_referans_ayri(self):
        paket = parca_referans("yeniden_k03_eksik_pul", "T01.jpg")
        self.assertTrue(paket["ok"])
        self.assertTrue(paket["pul"]["yol"])
        self.assertTrue(paket["segman"]["yol"])
        self.assertTrue(paket["rulman"]["yol"])
        self.assertNotEqual(paket["pul"]["yol"], paket["segman"]["yol"])
        self.assertNotEqual(paket["segman"]["yol"], paket["rulman"]["yol"])

    def test_oncelik_oturum_yuklenir(self):
        liste = KOK / "gelistirme" / "dogrulama" / "oncelik_liste.json"
        if not liste.is_file():
            self.skipTest("oncelik listesi yok")
        oncelik = oncelik_oturumlar()
        self.assertEqual(oncelik[0]["klasor"], "yeniden_k03_eksik_pul")
        self.assertLess(sum(len(o["kareler"]) for o in oncelik), 319)


if __name__ == "__main__":
    unittest.main()
