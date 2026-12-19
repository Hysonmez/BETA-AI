"""Gerçek kart ve zamanı beklemeden kontrollü gizleme sınamaları."""

from io import StringIO
from unittest import TestCase
from unittest.mock import patch

from demo import demo, gorunen, hata_metni
from src.izleme import Olcum, paket_oku, sabitle
from src.kaynak import Dosya, Hdc2010


def akis(son, adet=90):
    metin = "saniye,temp,rh\n" + "".join(
        f"{i},20,{60 if i < 60 else son}\n" for i in range(adet))
    return Dosya(StringIO(metin))


class DemoTesti(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paket = paket_oku()

    def test_tahmin_bir_kez_ve_gelecek_sakli(self):
        with patch("demo.ekrana") as ekran, patch("demo.sabitle", wraps=sabitle) as model:
            a, x = demo(akis(81.2345), self.paket, True)
            self.assertEqual(model.call_count, 1)
            self.assertEqual(len(model.call_args.args[0]), 60)
            self.assertNotIn("81.2345", str(ekran.call_args_list[0]))
            self.assertIn("81.2345", str(ekran.call_args_list[-1]))
            b, y = demo(akis(51.2345), self.paket, True)
        self.assertEqual(a, b)
        self.assertNotEqual(a.karsilastir(x[89]), b.karsilastir(y[89]))
        self.assertEqual(gorunen(a, 89), ("tahmin", a.rh30))
        self.assertEqual(gorunen(a, 90), ("bilinmiyor", None))
        self.assertEqual(gorunen(a, 90, Olcum(90, 20, 44)), ("gerçek", 44))

    def test_kisa_akis_hedef_uydurmaz(self):
        with patch("demo.ekrana"), patch("demo.yaz") as kayit:
            with self.assertRaises(EOFError):
                demo(akis(62, 89), self.paket, True, "bellek")
        self.assertNotIn(89, kayit.call_args.args[-1])

    def test_sifira_yuvarlanan_hata(self):
        self.assertEqual(hata_metni(0), "0.0000")
        self.assertEqual(hata_metni(0.000001), "<0.0001")

    def test_enter_beklerken_gecmis_guncellenir(self):
        # Donanım veya terminal açmadan 60 s ön veri, 2 s bekleme, 30 s doğrulama.
        with (patch("src.kaynak.kart_adi", return_value="YAPAY TEST"),
              patch("src.kaynak.aygit_bul"), patch("demo.ekrana"),
              patch("demo.enter", side_effect=[False, False, True]) as tus,
              patch.object(Hdc2010, "oku", side_effect=[Olcum(i, 21, 60 + i/100)
                                                        for i in range(92)]) as oku):
            k = Hdc2010()
            k.en_kisa = k.en_uzun = 1.0
            s, sakli = demo(k, self.paket)
        self.assertEqual(tus.call_count, 3)
        self.assertEqual(oku.call_count, 92)
        self.assertEqual((s.t, s.son), (61, 60.61))
        self.assertEqual(list(sakli), list(range(62, 92)))
