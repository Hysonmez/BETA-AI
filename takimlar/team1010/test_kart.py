"""Donanım gerektirmeyen akış, giriş ve etiket ayrımı testleri."""

from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from src.izleme import Olcum, paket_oku, sabitle
from src.juri_tahmin import girdi_oku
from src.kaynak import Dosya, Hdc2010, cevir
from src.puanla import p95, puanla


class Bellek:
    name = "ornek_001.csv"

    def __init__(self, metin):
        self.metin = metin

    def open(self, **kwargs):
        return StringIO(self.metin)


class KartTesti(TestCase):
    def test_iio_birimleri(self):
        ham = {"in_temp_raw": 32768, "in_humidityrelative_raw": 32768,
               "in_temp_scale": 165000 / 65536, "in_humidityrelative_scale": 100000 / 65536,
               "in_temp_offset": -15887.515151}
        with patch("src.kaynak.kanal", side_effect=lambda _, ad: ham[ad]):
            temp, rh = cevir(None)
            self.assertAlmostEqual(temp, 42.5)
            self.assertAlmostEqual(rh, 50.0)
            ham["in_temp_raw"] = -1
            with self.assertRaises(ValueError):
                cevir(None)

    def test_saat_sapmasi_ve_okuma_hatasi(self):
        with (patch("src.kaynak.kart_adi", return_value="YAPAY TEST"),
              patch("src.kaynak.aygit_bul"), patch("src.kaynak.time") as saat,
              patch("src.kaynak.cevir", return_value=(20, 60)) as sensor):
            saat.time.side_effect = [100.0, 101.01, 102.6]
            saat.monotonic.side_effect = [50, 50, 51.01, 51.01, 52.6, 52.6]
            k = Hdc2010()
            self.assertEqual(k.oku(), Olcum(101, 20, 60))
            with self.assertRaisesRegex(OSError, "1 Hz"):
                k.oku()
            sensor.side_effect = OSError("veri yok")
            with self.assertRaisesRegex(OSError, "veri yok"):
                k.oku()

    def test_girdi_60_saniye_fazlasi_reddedilir(self):
        veri = "saniye,temp,rh\n" + "".join(f"{i},20,60\n" for i in range(60))
        g = girdi_oku(Bellek(veri))
        k = sabitle(g, paket_oku())
        self.assertEqual(k.t, 59)
        self.assertEqual(len(k.egri), 30)
        with self.assertRaises(ValueError):
            girdi_oku(Bellek(veri + "60,20,61\n"))
        with self.assertRaises(ValueError):
            Dosya(StringIO("saniye,temp,rh,deger\n"))

    def test_gercek_girdinin_etkisi_ve_sabit_egri(self):
        paket = paket_oku()
        g = [Olcum(i, 20, 61) for i in range(60)]
        a = sabitle(g, paket)
        g[-1] = Olcum(59, 20, 80)
        b = sabitle(g, paket)
        self.assertNotEqual(a.egri, b.egri)
        self.assertTrue(any("Aşırı" in u for u in b.uyarilar))
        self.assertEqual(a.son, 61)

    def test_etiket_eslesmesi(self):
        p = Bellek("dosya_adi,son,ortalama10,trend30,ms,alt30,ust30,rh_30\n"
                   "a,32,33,34,1,28,32,30\nb,50,51,50,2,50,54,52\n")
        y = "dosya_adi,deger\nb,50\na,31\n"
        s = puanla(p, Bellek(y))
        self.assertEqual(s["metrik_degeri"], 1.5)
        self.assertEqual(s["ornek_sayisi"], 2)
        self.assertAlmostEqual(p95([1, 2]), 1.95)
        for v in (y + "a,30\n", y.replace("a,31", ""), y.replace("31", "nan")):
            with self.assertRaises(ValueError):
                puanla(p, Bellek(v))
