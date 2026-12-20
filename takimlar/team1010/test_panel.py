"""Yerel terminal testleri. Kart veya gizli test verisi kullanmaz."""

import io
import os
import sys
import unittest
from unittest.mock import patch

import demo
from src.izleme import Olcum, Sabit, paket_oku
from src.kaynak import Dosya, Hdc2010
from src.panel import ANSI, Panel


class Terminal(io.StringIO):
    def isatty(self):
        return True


def akit(son=81.2345, adet=90):
    veri = "saniye,temp,rh\n" + "".join(
        f"{i},20,{60 if i < 60 else son}\n" for i in range(adet))
    return Dosya(io.StringIO(veri))


class PanelTesti(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paket = paket_oku()

    def oynat(self, kaynak, sutun=108, satir=32, renk=True):
        tampon = Terminal()
        with (patch("demo.sleep"), patch.object(sys, "stdout", tampon),
              patch("src.panel.shutil.get_terminal_size", return_value=(sutun, satir)),
              patch.dict(os.environ, {"TERM": "xterm-256color"}, clear=False)):
            if renk:
                os.environ.pop("NO_COLOR", None)
            else:
                os.environ["NO_COLOR"] = "1"
            sonuc = demo.demo(kaynak, self.paket, panel=True)
        return sonuc, tampon.getvalue()

    def test_ayni_tahmin_yeni_okuma_sakli(self):
        with patch("demo.ekrana"):
            eski = demo.demo(akit(), self.paket, hizli=True)
        yeni, cikti = self.oynat(akit())
        self.assertEqual(eski, yeni)
        kareler = cikti.split("\033[H")[1:]
        self.assertEqual(len(kareler), 91)
        self.assertTrue(all("DOSYA OYNATMA" in k for k in kareler))
        self.assertTrue(all("81.2345" not in k for k in kareler[:-1]))
        self.assertIn("81.2345", kareler[-1])
        self.assertIn("Eğitim aralığı dışında", kareler[-1])
        self.assertIn("En yakın", kareler[-1])
        self.assertNotIn("CANLI", cikti)
        baska, diger = self.oynat(akit(51.2345))
        self.assertIn("Ayrışmıyor", diger)
        self.assertNotIn("En yakın", diger)
        self.assertEqual(yeni[0], baska[0])
        self.assertEqual(kareler[:-1], diger.split("\033[H")[1:-1])

    def test_boyut_ve_yedek(self):
        for w, h in [(80, 24), (96, 26), (120, 30), (148, 33)]:
            with self.subTest(sutun=w, satir=h):
                _, cikti = self.oynat(akit(), w, h)
                self.assertIn("03 / 03", cikti)
                for kare in cikti.split("\033[H")[1:]:
                    satirlar = ANSI.sub("", kare).replace("\033[K", "").replace("\033[J", "").splitlines()
                    self.assertLessEqual(len(satirlar), h-2)
                    self.assertTrue(all(len(s) < w for s in satirlar))
        _, kucuk = self.oynat(akit(), 60, 20)
        self.assertNotIn("03 / 03", kucuk)
        self.assertIn("KONTROLLÜ GİZLEME BİTTİ", kucuk)

    def test_renksiz_ve_yapay(self):
        _, ham = self.oynat(demo.YapayTest(), renk=False)
        self.assertIn("YAPAY TEST", ham)
        self.assertNotIn("CANLI", ham)
        self.assertNotIn("38;2;", ham)

    def test_kisa_akista_uydurma_yok(self):
        with self.assertRaises(EOFError):
            self.oynat(akit(adet=89))

    def test_renkli_panel_tty_gerektirir(self):
        with patch("sys.stdout", new_callable=io.StringIO) as buff:
            demo.demo(akit(), self.paket, hizli=True, panel=True)
        self.assertNotIn("\033", buff.getvalue())
        self.assertIn("DOSYA OYNATMA", buff.getvalue())

    def test_hizli_canli_yasak(self):
        with (patch.object(sys, "argv", ["demo.py", "--canli", "--panel", "--hizli"]),
              patch("sys.stderr", new_callable=io.StringIO) as buff,
              patch("demo.Hdc2010") as kart, self.assertRaises(SystemExit)):
            demo.main()
        kart.assert_not_called()
        self.assertIn("hızlandırma kapalı", buff.getvalue())

    def test_canli_akisin_kontrolu_sahte_okuyucu(self):
        with (patch("src.kaynak.kart_adi", return_value="O1 TEST"),
              patch("src.kaynak.aygit_bul"), patch("demo.girdiyi_temizle"),
              patch("demo.enter", side_effect=[False, False, True]),
              patch.object(Hdc2010, "oku", side_effect=[Olcum(i, 36, 17+i/100) for i in range(92)]) as oku,
              patch("demo.sabitle", wraps=demo.sabitle) as hesap):
            k = Hdc2010()
            k.en_kisa = k.en_uzun = 1.0
            (s, sakli), cikti = self.oynat(k)
        self.assertEqual((s.t, len(sakli), hesap.call_count, oku.call_count), (61, 30, 1, 92))
        self.assertIn("HAZIR", cikti)
        self.assertIn("30 s", cikti)
        self.assertIn("HDC2010 tipik", cikti)
        self.assertIn("Eğitim aralığı dışında", cikti)
        self.assertIn("En büyük saat sapması", cikti)

    def test_sonuc_ekraninda_aralik_ve_okuma_kaybi(self):
        for w, h in [(80, 24), (96, 26), (120, 30)]:
            with self.subTest(boyut=(w, h)):
                (s, _), cikti = self.oynat(akit(), w, h, renk=False)
                kareler = cikti.split("\033[H")[1:]
                alt, ust = s.araliklar[-1]
                for i, kare in enumerate(kareler[60:90]):
                    self.assertIn("SON ÖLÇÜM", kare)
                    self.assertIn(f"Kalan  {30-i:02} s", kare)
                    self.assertIn(f"{s.rh30:.4f}", kare)
                son = kareler[-1]
                self.assertIn("03 / 03", son)
                self.assertIn("+30 GERÇEK", son)
                self.assertIn("+30 SABİT TAHMİN", son)
                self.assertIn("Deneysel aralık", son)
                self.assertIn(f"{alt:.3f} – {ust:.3f}", son)
                self.assertIn("okuma hatasında", son)

    def test_ayni_olcek_ve_gorunen_esitlik(self):
        for hatalar, dolu, esit in [
                ([0, 1, 2], [0, 12, 24], 0),
                ([0, 0, 0], [0, 0, 0], 3),
                ([1.00003, 1.00004, 2], [12, 12, 24], 2),
                ([0.000001, 0.000089, 0.000075], [24, 24, 24], 3)]:
            with self.subTest(hatalar=hatalar):
                s = Sabit(59, 50 + hatalar[1], (50 + hatalar[0],)*30, ((48, 52),)*30, ())
                buf = Terminal()
                with (patch.object(sys, "stdout", buf),
                      patch.dict(os.environ, {"TERM": "xterm", "NO_COLOR": "1"}),
                      patch("src.panel.shutil.get_terminal_size", return_value=(93, 26))):
                    panel = Panel("YAPAY TEST", "birim testi", demo.buyuk, demo.hata_metni)
                    self.assertTrue(panel.sonuc(s, 50 + hatalar[2], (), 50, hatalar, "YAPAY",
                                                ["ölçek", "ölçüm", "tahmin"], [], "089 s"))
                metin = buf.getvalue()
                satirlar = [l for l in metin.splitlines() if " puan " in l]
                self.assertEqual([l.count("━") for l in satirlar], dolu)
                self.assertEqual(metin.count("Ayrışmıyor"), esit)
                self.assertEqual(metin.count("En yakın"), int(not esit))

    def test_uzun_uyarilarda_kaynak_ekranda_kalir(self):
        veri = "saniye,temp,rh\n" + "".join(f"{i},20,30\n" for i in range(59))
        veri += "".join(f"{i},22,100\n" for i in range(59, 90))
        for w, h in [(60, 20), (80, 24), (96, 26)]:
            with self.subTest(boyut=(w, h)):
                (s, _), cikti = self.oynat(Dosya(io.StringIO(veri)), w, h, renk=False)
                son = cikti.split("\033[H")[-1]
                self.assertNotIn("03 / 03", son)
                self.assertIn("DOSYA OYNATMA", son)
                self.assertIn("KONTROLLÜ GİZLEME BİTTİ", son)
                self.assertIn("Mutlak hata", son)
                self.assertEqual(len(s.uyarilar), 4)
                for uyari in (*s.uyarilar, "Tahmin ve aralık burada doğrulanmadı."):
                    self.assertIn(uyari, son)
                self.assertNotRegex(son, ANSI)
                satirlar = sum(max(1, (len(l) + w - 1) // w) for l in son.splitlines())
                self.assertLessEqual(satirlar, h - 2)

    def test_dumb_terminal_kacis_kodu_yazmaz(self):
        with (patch.dict(os.environ, {"TERM": "dumb"}),
              patch.object(sys, "stdout", Terminal()) as buf):
            demo.demo(akit(), self.paket, hizli=True, panel=True)
        self.assertNotIn("\033", buf.getvalue())
        self.assertIn("DOSYA OYNATMA", buf.getvalue())
        self.assertIn("KONTROLLÜ GİZLEME BİTTİ", buf.getvalue())

    def test_sicaklik_ve_isaretli_sifir(self):
        for temp, rh in [(-3.5, 60), (0, 60), (0, -0.0)]:
            with self.subTest(temp=temp, rh=rh):
                veri = "saniye,temp,rh\n" + "".join(f"{i},{temp},{rh}\n" for i in range(90))
                _, cikti = self.oynat(Dosya(io.StringIO(veri)), renk=False)
                hazir = cikti.split("\033[H")[60]
                self.assertIn("60/60", hazir)
                self.assertIn("-3.50 °C" if temp < 0 else "SICAKLIK", hazir)
                self.assertIn("KONTROLLÜ GİZLEME BİTTİ", cikti)
                self.assertIn("HDC2010 tipik", cikti)
                self.assertNotIn("CANLI", cikti)
