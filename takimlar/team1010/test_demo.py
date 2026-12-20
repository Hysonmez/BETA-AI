"""Gerçek kart ve zamanı beklemeden kontrollü gizleme sınamaları."""

from io import StringIO
from unittest import TestCase
from unittest.mock import Mock, patch

from demo import demo, enter, gorunen, hata_metni, main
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
              patch("demo.girdiyi_temizle") as temizle,
              patch("demo.enter", side_effect=[False, False, True]) as tus,
              patch.object(Hdc2010, "oku", side_effect=[Olcum(i, 21, 60 + i/100)
                                                        for i in range(92)]) as oku):
            k = Hdc2010()
            k.en_kisa = k.en_uzun = 1.0
            s, sakli = demo(k, self.paket)
        self.assertEqual(tus.call_count, 3)
        temizle.assert_called_once()
        self.assertEqual(oku.call_count, 92)
        self.assertEqual((s.t, s.son), (61, 60.61))
        self.assertEqual(list(sakli), list(range(62, 92)))

    def test_sadece_bos_enter(self):
        with (patch("demo.sys.stdin", StringIO("x\n\n")),
              patch("demo.select", side_effect=[([], [], [])] + [([1], [], [])] * 3)):
            self.assertFalse(enter())
            self.assertFalse(enter())
            self.assertTrue(enter())
            with self.assertRaises(EOFError):
                enter()

    def test_terminal_gerekli(self):
        with (patch("demo.sys.argv", ["demo.py", "--canli"]), patch("demo.Hdc2010"),
              patch("demo.sys.stdin", StringIO()), patch("demo.sys.stderr", StringIO()) as err,
              patch("demo.demo") as calis, self.assertRaises(SystemExit)):
            main()
        calis.assert_not_called()
        self.assertIn("etkileşimli", err.getvalue())

    def test_okuma_hatasinda_kontrollu_deney_durur(self):
        for n in (0, 59, 60, 67, 89):
            k = Mock(kart="YAPAY TEST", kaynak="YAPAY TEST")
            k.oku.side_effect = [Olcum(i, 20, 60) for i in range(n)] + [OSError("IIO hatası")]
            with (patch("demo.ekrana") as ekran, patch("demo.sabitle", wraps=sabitle) as model,
                  self.assertRaisesRegex(OSError, "IIO hatası")):
                demo(k, self.paket, True)
            self.assertEqual(model.call_count, int(n >= 60))
            self.assertNotIn("GİZLEME BİTTİ", str(ekran.call_args_list))

    def test_trend_gecmisten_ve_uyari_kayitta(self):
        with patch("demo.ekrana") as ekran, patch("demo.yaz") as kayit:
            demo(akis(81.2345), self.paket, True, "bellek")
        self.assertEqual(kayit.call_args.kwargs["trend"], 60)
        self.assertIn("yayılım", str(kayit.call_args.kwargs["mesajlar"]))
        self.assertIn("+30 trend 60.0000", str(ekran.call_args_list[0]))
        self.assertIn("TREND 21.2345", str(ekran.call_args_list[-1]))
