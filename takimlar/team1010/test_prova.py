"""Yapay birim testleri. Sensör, sistem saati, dosya ve kullanıcı girişi gerekmez."""

import json
from pathlib import Path
from statistics import fmean, quantiles
from unittest import TestCase
from unittest.mock import Mock, patch

import kart
from src.akis import KayipIzleyici, uyarilari_acikla
from src.izleme import Olcum, paket_oku, sabitle
from src.kaynak import Hdc2010


class Saat:
    sn = 0.0
    sayac = 0

    def sleep(self, sure):
        self.sn += sure

    def monotonic(self):
        return self.sn

    time = monotonic

    def perf_counter_ns(self):
        self.sayac += 1000000
        return self.sayac


class ProvaTesti(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paket = paket_oku()

    def dene(self, eksik=(), gelecek=65, adet=10):
        saat, olaylar = Saat(), []

        def oku(_):
            i = int(saat.sn) - 1
            if i in eksik:
                raise OSError("Yapay okuma kaybı")
            j = i % 90
            return 20, 60 + j / 100 if j < 60 else gelecek + i // 90

        def kaydet(olay, **veri):
            if olay == "sabit":
                self.assertEqual(saat.sn, veri["t"])
                self.assertLess(veri["sabitleme_mono"], veri["sonraki_hedef_mono"])
            olaylar.append(dict(olay=olay, **veri))

        with (patch("src.kaynak.kart_adi", return_value="YAPAY TEST"),
              patch("src.kaynak.aygit_bul"), patch("src.kaynak.time", saat),
              patch("src.kaynak.cevir", side_effect=oku), patch("kart.time", saat),
              patch("kart.PENCERE", adet), patch("builtins.print")):
            sonuc = kart.prova(Hdc2010(), self.paket, kaydet)
        json.dumps([olaylar, sonuc], allow_nan=False)
        return olaylar, sonuc

    def test_on_pencere_tam_ve_ortusmesiz(self):
        olaylar, ozet = self.dene()
        okumalar = [e["saniye"] for e in olaylar if e["olay"] == "okuma"]
        self.assertEqual(okumalar, list(range(1, 901)))
        sabit = [e for e in olaylar if e["olay"] == "sabit"]
        self.assertEqual([e["hedef30"] for e in sabit], list(range(90, 901, 90)))
        self.assertEqual(ozet["gecerli"], 10)
        self.assertEqual(ozet["gecersiz"], 0)
        self.assertEqual(ozet["egitim_disi_pencere"], 10)
        self.assertEqual(ozet["sure_sn"], 900)
        self.assertEqual(ozet["aralik_sn"]["n"], 899)
        self.assertEqual(ozet["aralik_sn"]["ort"], 1)
        self.assertEqual(ozet["gecikme_ms"]["p95"], 1)
        self.assertEqual(ozet["nem_RH"]["maks"], 74)
        with patch("builtins.print") as ekran:
            kart.goster(ozet)
        self.assertIn("10 geçerli", str(ekran.call_args_list))
        self.assertAlmostEqual(sabit[0]["trend30"], 60.89)
        for ad in ("model", "son", "trend30"):
            alan = "model30" if ad == "model" else ad
            hatalar = [abs(v[alan] - (65 + i)) for i, v in enumerate(sabit)]
            self.assertAlmostEqual(ozet["hata_RH_puani"][ad]["mae"], fmean(hatalar))
            self.assertAlmostEqual(ozet["hata_RH_puani"][ad]["p95"],
                                   quantiles(hatalar, n=100, method="inclusive")[94])

    def test_gelecek_degisince_uc_tahmin_de_sabit(self):
        a, _ = self.dene(adet=1, gelecek=41)
        b, _ = self.dene(adet=1, gelecek=82)
        self.assertEqual(a[:61], b[:61])
        self.assertEqual(a[60]["olay"], "sabit")
        self.assertEqual(a[61]["i"], 60)
        self.assertNotEqual(a[-1]["gercek30"], b[-1]["gercek30"])

    def test_uyari_dahil_eksik_haric_yerine_yenisi_yok(self):
        olaylar, s = self.dene(eksik={4, 90+60, 180+89}, adet=4)
        self.assertEqual([e["no"] for e in olaylar if e["olay"] == "sabit"], [2, 3, 4])
        self.assertEqual([e["no"] for e in olaylar if e["olay"] == "gecersiz"], [1, 2, 3])
        self.assertEqual((s["gecerli"], s["gecersiz"], s["gecersiz_okuma"]), (1, 3, 3))
        self.assertEqual(s["aralik_sn"]["maks"], 2)
        self.assertEqual(s["egitim_disi_pencere"], 3)
        self.assertAlmostEqual(s["hata_RH_puani"]["son"]["mae"], 68 - 60.59)
        self.assertEqual(s["sure_sn"], 360)

    def test_sifir_gecerli_pencerede_puan_yok(self):
        _, s = self.dene(eksik=range(90), adet=1)
        self.assertEqual(s["gecersiz_okuma"], 90)
        self.assertEqual(s["gecerli"], 0)
        for ad in ("aralik_sn", "hata_RH_puani", "kapsama_yuzde", "nem_RH", "gecikme_ms"):
            self.assertIsNone(s[ad])
        with patch("builtins.print") as ekran:
            kart.goster(s)
        self.assertIn("hesaplanamadı", str(ekran.call_args_list))

    def test_on_kontrol_sabit_ve_egitim_disi(self):
        saat = Saat()
        with (patch("src.kaynak.kart_adi", return_value="YAPAY TEST"),
              patch("src.kaynak.aygit_bul"), patch("src.kaynak.time", saat),
              patch("src.kaynak.cevir", return_value=(36.7, 17)),
              patch("kart.time", saat), patch("builtins.print") as ekran):
            sonuc = kart.kontrol(Hdc2010(), self.paket)
            kart.goster(sonuc)
        self.assertEqual(sonuc["gecerli_okuma"], 10)
        self.assertEqual(sonuc["aralik_sn"]["n"], 9)
        self.assertEqual(sonuc["sure_sn"], 10)
        for metin in ("Son nem", "Son sıcaklık", "tipik", "sabit kaldı"):
            self.assertIn(metin, str(ekran.call_args_list))

    def test_depo_icinde_prova_ciktisi_yok(self):
        with (patch("kart.tempfile.gettempdir", return_value=str(Path(__file__).parent)),
              patch("kart.tempfile.mkdtemp") as olustur):
            with self.assertRaises(ValueError):
                kart.prova_dizini()
            olustur.assert_not_called()

    def test_izle_gecici_hata_donus_ve_erisim_engeli(self):
        k = Mock(saniye=0, son_sapma=0)

        def oku():
            sn = k.saniye
            k.saniye += 1
            if sn in (60, 62):
                raise OSError("Yapay hata")
            if sn == 63:
                raise PermissionError()
            return Olcum(sn, 20, 60)

        k.oku.side_effect = oku
        with patch("builtins.print") as ekran, self.assertRaises(PermissionError):
            kart.izle(k, self.paket)
        durumlar = [c.args[1] for c in ekran.call_args_list if len(c.args) == 4]
        self.assertEqual(durumlar[-3:], ["TAHMİN", "ÖLÇÜM", "BİLİNMİYOR"])

    def test_kapsamalar_ayri(self):
        g = [Olcum(i, 20, 60) for i in range(60)]
        s = sabitle(g, self.paket)
        y = [Olcum(60+i, 20, rh) for i, rh in enumerate(s.egri)]
        y[0] = Olcum(60, 20, 0)
        r = kart.karsilastir(s, 60, y)
        self.assertTrue(r["kapsama30"])
        self.assertAlmostEqual(r["nokta_kapsama"], 29/30)
        self.assertFalse(r["egri_kapsama"])

    def test_sabit_girdi_uyarisi_ve_kayma(self):
        for t, rh, beklenen in ((20, 60, 60.07132264926), (36.7, 17, 17.10110568072)):
            g = [Olcum(i, t, rh) for i in range(60)]
            s = sabitle(g, self.paket)
            self.assertAlmostEqual(s.rh30, beklenen, places=8)
            mesaj = " ".join(uyarilari_acikla(g, s, self.paket, canli=False))
            self.assertIn("T yayılım", mesaj)
            self.assertIn("RH yayılım", mesaj)
            self.assertEqual("T son" in mesaj, rh == 17)
            self.assertEqual("RH son" in mesaj, rh == 17)
            self.assertEqual("Varsayımsal" in mesaj, rh == 17)

    def test_kayip_tek_cagri_sinir_ve_yeniden_hazirlik(self):
        k = KayipIzleyici(self.paket)
        with patch("src.akis.sabitle", wraps=sabitle) as model:
            for i in range(59):
                k.adim(i, Olcum(i, 20, 60))
            self.assertEqual(k.adim(59, None), ("BİLİNMİYOR", None))
            model.assert_not_called()
            for i in range(60, 120):
                k.adim(i, Olcum(i, 20, 61))
            for i in range(120, 150):
                etiket, deger = k.adim(i, None)
                self.assertEqual((etiket, deger), ("TAHMİN", k.sabit.egri[i-120]))
            self.assertEqual(k.adim(150, None), ("BİLİNMİYOR", None))
            self.assertEqual(k.adim(151, Olcum(151, 20, 62)), ("ÖLÇÜM", 62))
            self.assertEqual(k.adim(152, None), ("BİLİNMİYOR", None))
            model.assert_called_once()
            for i in range(153, 213):
                k.adim(i, Olcum(i, 20, 63))
            self.assertEqual(k.adim(213, None)[0], "TAHMİN")
            self.assertEqual(k.sabit.son, 63)
            self.assertEqual(model.call_count, 2)
            k.adim(214, Olcum(214, 20, 64))
            self.assertEqual(k.adim(215, None), ("BİLİNMİYOR", None))
            self.assertEqual(model.call_count, 2)

    def test_kayip_zaman_hatasi(self):
        k = KayipIzleyici(self.paket)
        k.adim(0, None)
        for i in (0, 2):
            with self.assertRaises(ValueError):
                k.adim(i, None)
        with self.assertRaises(ValueError):
            k.adim(1, Olcum(2, 20, 60))
