"""Küçük yapay diziler; gerçek doğrulama sonuçlarına katılmaz."""

from datetime import date
from io import BytesIO
import unittest
from unittest.mock import Mock

import numpy as np

from src.izleme import Olcum, sabitle
from src.tahmin import basitler, cikar, ozellik
from training.deney import goreli, karar, ozet
from training.ufuklar import yaricap
from training.veri import AYRIM, GUN, TEST, gun_oku, pencereler, sinirlar


class DeneyTesti(unittest.TestCase):
    def setUp(self):
        self.dizi = [(20.0, 10 + i / 10) for i in range(180)]
        self.olcum = [Olcum(i, temp, rh) for i, (temp, rh) in enumerate(self.dizi)]
        self.model = {"sabit": 0.5, "katsayi": [0.0] * 20}
        self.paket = {"modeller": [self.model] * 30, "yari_genislik": [1] * 30,
                      "min": [-100] * 20, "max": [100] * 20, "yayilim99": [30, 30]}

    def test_t59_t89_ve_ortusmeme(self):
        (i, g, y), (j, g2, _) = pencereler(self.dizi, 90)
        self.assertEqual((i, j), (0, 90))
        self.assertEqual(g, self.dizi[:60])
        self.assertEqual((g[-1][1], y[0], y[-1], g2[0][1]), (15.9, 16, 18.9, 19))
        self.assertAlmostEqual(basitler(g)["trend30"], y[-1])
        self.assertAlmostEqual(basitler(g)["ortalama10"], 15.45)

    def test_sonraki_degerler_girdiyi_degistirmez(self):
        _, g, y = next(pencereler(self.dizi, 90))
        self.dizi[60:90] = [(25, 88)] * 30
        _, g2, y2 = next(pencereler(self.dizi, 90))
        self.assertNotEqual(y, y2)
        self.assertEqual(ozellik(g), ozellik(g2))
        with self.assertRaises(ValueError):
            cikar(self.dizi[:61], [self.model])

    def test_sifir_payda_ve_karar(self):
        self.assertIsNone(goreli(0, 0))
        deger = np.array([5.0, 5.0])
        s = ozet(deger, dict.fromkeys(("son", "ortalama10", "trend30", "ridge", "agac"), deger))
        self.assertEqual(karar({"tum": s, "a": s, "b": s})[1], "DUR")

    def test_iki_gun_ve_on_yuzde(self):
        def gun(mae):
            y = np.zeros(1)
            return ozet(y, {k: np.array([v]) for k, v in
                            zip(("son", "ortalama10", "trend30", "ridge", "agac"), (10, 11, 12, 11, mae))})
        for a, b, beklenen in [(9, 9, "DEVAM"), (9.1, 9.1, "DUR"), (6, 10, "DUR")]:
            self.assertEqual(karar({"tum": gun((a+b)/2), "a": gun(a), "b": gun(b)})[1], beklenen)

    def test_eksik_olcum_ve_hedef(self):
        for j in (0, 59, 65, 89):
            dizi = self.dizi.copy()
            dizi[j] = None
            self.assertEqual([i for i, *_ in pencereler(dizi, 90)], [90])
        with self.assertRaises(ValueError):
            ozellik([(20, 40)] * 59 + [(20, float("nan"))])
        with self.assertRaises(ValueError):
            ozet(np.array([1.0, 1.0]), {"son": np.array([1.0])})

    def test_sabit_sinyal(self):
        g = [(21.5, 62.0)] * 60
        self.assertEqual(set(basitler(g).values()), {62.0})
        self.assertEqual(ozellik(g), [21.5] + [0.0] * 9 + [62.0] + [0.0] * 9)

    def test_sureksizlik_ve_yinelenen_saniye(self):
        for i in (28, 30, 27):
            dizi = self.olcum[:60]
            dizi[29] = Olcum(i, 20, 30)
            with self.assertRaises(ValueError):
                sabitle(dizi, self.paket)

    def test_karsilastirma_yalniz_t30(self):
        k = sabitle(self.olcum[:60], self.paket)
        self.assertEqual((k.t, k.son), (59, 15.9))
        with self.assertRaises(ValueError):
            k.karsilastir(self.olcum[88])
        a, b = k.karsilastir(self.olcum[89])
        self.assertAlmostEqual(a, 2.5)
        self.assertAlmostEqual(b, 3)

    def test_sabit_egri_ve_vazgecme(self):
        k = sabitle(self.olcum[:60], self.paket)
        self.olcum[60:] = []
        self.assertEqual(len(k.egri), 30)
        self.assertIsNone(k.deger(59))
        self.assertAlmostEqual(k.deger(60), 16.4)
        self.assertEqual(k.deger(89), k.rh30)
        self.assertIsNone(k.deger(90))
        self.assertTrue(k.uyarilar)
        self.assertAlmostEqual(k.araliklar[29][1] - k.araliklar[29][0], 2)

    def test_bolumlerin_sonunda_90_saniye_bosluk(self):
        self.assertEqual(TEST, date(2020, 1, 1))
        for _, bitis in AYRIM.values():
            self.assertLessEqual(bitis, TEST)
            self.assertEqual(sinirlar(bitis - GUN, bitis)[1], 86400 - 90)

    def test_ayri_ufuk_kalibrasyonu(self):
        y = np.array([[i, 2*i] for i in range(1, 20)])
        self.assertEqual(yaricap(y, np.zeros_like(y)), [18, 36])
        with self.assertRaises(ValueError):
            yaricap(y[:3], y[:3])

    def test_ham_saat_boslugu_ve_cift_kayit(self):
        yol = Mock()
        yol.open.return_value = BytesIO(
            b"indeks,rh,temp,time\n"
            b"1,50,22,2019-12-31 00:00:00\n"
            b"2,51,21,2019-12-31 00:00:02\n"
            b"3,53,21,2019-12-31 00:00:02\n"
            b"4,53,21,2019-12-31 00:00:03\n"
            b"5,,21,2019-12-31 00:00:04\n"
            # Sınırda yalnız zaman var. Sensör sütunları çözülürse test düşer.
            b",2020-01-01 00:00:00\n")
        (gun, _, dizi), = gun_oku(yol, TEST - GUN, TEST)
        self.assertEqual(gun, TEST - GUN)
        self.assertEqual(dizi[:5], [(22, 50), None, None, (21, 53), None])
        self.assertEqual(len(dizi), 86400 - 90)
        self.assertFalse(list(pencereler(dizi, 90)))


if __name__ == "__main__":
    unittest.main()
