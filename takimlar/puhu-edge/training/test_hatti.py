"""Sentetik doğrulamalar. Dış kaynak ya da ekran kartı gerekmez."""
from collections import defaultdict
import csv
import io
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from colab_calistir import sentetik
from degerlendir_ablasyon import ap50, bastir, coz, hazir, rapor
from egit import algi_kaybi, hedefler
from ortak import Veri, iyilestir, kirp, koseler, sinir
from modeller import Havuz
from open_images import LISANS, adresler, bilgi, don, kutular, tara
from veri_hazirla import Kopyalar, atif_yaz, dizin_ac, isle, ozet, parlaklik, sirala, yaz, yollar
from veri_hazirla import hazirla, kesinlestir, oku, sec


class OlcumTesti(unittest.TestCase):
    def setUp(self):
        self.y = np.array([[0, 10, 10, 8, 8], [1, 10, 10, 8, 8]])
        self.t = np.array([[0, .9, 6, 6, 14, 14], [1, .8, 6, 6, 14, 14]])

    def test_tam(self):
        sonuc = rapor([(self.y, self.t)]*4, 40)
        self.assertEqual(sonuc["mAP50"]["GA95"], [1, 1])

    def test_yanlis_ve_bos(self):
        t = np.vstack(([0, .99, 0, 0, 1, 1], self.t))
        self.assertEqual(rapor([(self.y, t)])["mAP50"]["AP50"], .75)
        self.assertEqual(rapor([(self.y, self.t[:0])])["mAP50"]["AP50"], 0)

    def test_tekrar(self):
        v = hazir([(self.y, np.vstack((self.t, self.t))), (self.y, self.t[:0])], 0)
        self.assertAlmostEqual(ap50(v, np.ones(2)), 51/101)

    def test_nms(self):
        t = bastir(np.array([[10, 10, 8, 8, .91, .82]]*2), (40, 40))
        np.testing.assert_allclose(t[:, 0], [0, 1])
        np.testing.assert_allclose(t[:, 2:], self.t[:, 2:])

    def test_cozum(self):
        x = torch.zeros(1, 7, 2, 2)
        x[0, :4, 0, 1] = torch.tensor([.25, .5, np.log(2), 0])
        np.testing.assert_allclose(coz([x])[0, 1], [10, 4, 16, 8, .25, .25])

    def test_negatif(self):
        p = [torch.zeros(1, 7, n, n, requires_grad=True) for n in (80, 40, 20)]
        kayip = algi_kaybi(p, hedefler([np.empty((0, 5))]))
        kayip.backward()
        self.assertTrue(torch.isfinite(kayip) and p[0].grad[:, 4].sum() > 0)

    def test_grup_maskesi(self):
        p = [torch.zeros(1, 7, n, n, requires_grad=True) for n in (80, 40, 20)]
        y = hedefler([np.array([[-1, 64, 64, 64, 64]])])
        algi_kaybi(p, y).backward()
        for t in p:
            self.assertEqual(t.grad[0, 4, t.size(2)//10, t.size(2)//10], 0)
            self.assertGreater(t.grad[0, 4, 0, 0], 0)

    def test_sinif_ayrimi(self):
        # İnsan kutusu araç çıktısını her karede bastırmalı.
        p = [torch.zeros(1, 7, n, n, requires_grad=True) for n in (80, 40, 20)]
        y = hedefler([np.array([[-1, 320, 320, 640, 640], [0, 40, 40, 10, 10]])])
        algi_kaybi(p, y).backward()
        self.assertEqual(p[0].grad[0, 4, 0, 0], 0)
        self.assertLess(p[0].grad[0, 4, 5, 5], 0)
        self.assertLess(p[0].grad[0, 5, 5, 5], 0)
        self.assertGreater(p[0].grad[0, 6, 5, 5], 0)

    def test_kirpma(self):
        im = np.zeros((300, 400, 3), np.uint8)
        im[100:150, 200:280] = 255
        np.random.seed(3)
        tam = 0
        for _ in range(50):
            x, y = kirp(im, np.array([[1, .6, 125/300, .2, 50/300]], np.float32))
            for c, u, v, w, h in y[y[:, 0] >= 0]:
                tam += 1
                boy = np.array([x.shape[1], x.shape[0]]*2)
                l, t, r, b = (koseler(np.array([[u, v, w, h]]))[0]*boy).round().astype(int)
                self.assertTrue((x[t:b, l:r] == 255).all())
                self.assertEqual((x > 0).all(2).sum(), (r-l)*(b-t))
        self.assertGreater(tam, 10)

    def test_havuz(self):
        ag = Havuz(256).eval()
        x = torch.randn(1, 256, 20, 20)
        with torch.no_grad():
            a = ag.conv1(x)
            b = [torch.nn.functional.max_pool2d(a, k, 1, k//2) for k in (5, 9, 13)]
            torch.testing.assert_close(ag(x), ag.conv2(torch.cat([a, *b], 1)))

    def test_dolgu(self):
        x = torch.full((1, 3, 640, 640), 114/255)
        y, _ = iyilestir(lambda z: z.new_tensor(3.), x, sinir(torch.tensor([[400, 640]])))
        self.assertTrue(torch.equal(y[:, :, 400:], x[:, :, 400:]))
        self.assertTrue((y[:, :, :400] == 1).all())


class VeriTesti(unittest.TestCase):
    def test_ayrim(self):
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp)
            sentetik(kok / "ham")
            hazirla(kok / "ham", kok, True)
            with patch("veri_hazirla.piksel", side_effect=AssertionError):
                hazirla(kok / "ham", kok, True)
            kayit = oku(kok / "manifest.json")
            self.assertFalse((kok / "test-seti").exists())
            self.assertTrue((kok / "inceleme_00.jpg").is_file())
            self.assertTrue(all(r["isik"] for r in kayit if r["split"] != "train"))
            self.assertFalse({x for r in kayit if r["split"] == "train" for x in r["yazar"]} &
                             {x for r in kayit if r["split"] == "aday" for x in r["yazar"]})
            self.assertEqual(len(kayit), 20)
            self.assertEqual(len({r["sha256"] for r in kayit}), 20)
            aday = next(r["ad"] for r in kayit if r["split"] == "aday")
            (kok / "disla.txt").write_text(aday)
            kesinlestir(kok, True)
            son = oku(kok / "manifest.json")
            test = {r["ad"] for r in son if r["split"] == "test"}
            self.assertEqual(len(test), 4)
            self.assertNotIn(aday, test)
            with (kok / "test-seti/ATIF.csv").open() as f:
                self.assertEqual({r["kimlik"] for r in csv.DictReader(f)}, test)
            r = next(r for r in son if r["split"] == "train")
            r.update(grup=[[0, .5, .5, .5, .5]], tam=False)
            yaz(kok / "manifest.json", son)
            yaz(kok / "yoksay.json", {r["ad"]: [[.2, .2, .1, .1]]})
            satir = next(y for yol, y in Veri(kok, "train", True).satir if yol.stem == r["ad"])
            self.assertEqual((satir[:, 0] == -1).sum(), 2)
            train = {r["ad"] for r in son if r["split"] == "train"}
            for yol in (kok / "kalibrasyon.txt").read_text().split():
                self.assertIn(Path(yol).stem, train)
            with self.assertRaises(ValueError):
                kesinlestir(kok, True)

    def test_inceleme(self):
        with tempfile.TemporaryDirectory() as tmp:
            kok = Path(tmp)
            dizin_ac(kok, "aday")
            liste, atif = [], []
            for i in range(170):
                ad = f"{i:016x}"
                jpg, txt = yollar(kok, "aday", ad)
                cv2.imwrite(str(jpg), np.full((40, 40, 3), i%64, np.uint8))
                txt.write_text(f"{i%2} 0.5 0.5 0.4 0.4\n")
                liste.append(dict(ad=ad, split="aday", yazar=[ad], grup=[], tam=True, isik=1,
                                  kaynak="validation", sha256=ozet(jpg), etiket_sha256=ozet(txt),
                                  sinif=[i%2]))
                atif.append([ad, "örnek", "başlık, örnek", "https://example.org/"+ad, LISANS, "JPEG"])
            atif_yaz(kok / "aday/ATIF.csv", atif)
            (kok / "disla.txt").write_text("\n".join(r["ad"] for r in liste[:40]))
            yaz(kok / "manifest.json", liste+[dict(split="train", yazar=[liste[-1]["ad"]])])
            with self.assertRaisesRegex(ValueError, "yazar"):
                kesinlestir(kok)
            yaz(kok / "manifest.json", liste)
            kesinlestir(kok)
            test = kok / "test-seti"
            self.assertEqual(len(list((test / "goruntuler").glob("*.jpg"))), 130)
            self.assertEqual(len(list((test / "etiketler").glob("*.txt"))), 130)
            with (test / "ATIF.csv").open() as f:
                self.assertEqual([r["kimlik"] for r in csv.DictReader(f)],
                                 [r["ad"] for r in liste[40:]])

    def test_tabaka(self):
        havuz = [dict(ad=str(i), sinif=[i%2], isik=i%10+1) for i in range(300)]
        a = sec(havuz, 130, 67)
        self.assertEqual(a, sec(havuz[::-1], 130, 67))
        self.assertEqual(len(a), 130)
        self.assertEqual(len({r["isik"] for r in a}), 10)


class KaynakTesti(unittest.TestCase):
    def test_donus(self):
        k = (.2, .35, .1, .3)
        np.testing.assert_allclose(don(k, 90), (.35, .8, .3, .1))
        np.testing.assert_allclose(don(k, 180), (.8, .65, .1, .3))
        np.testing.assert_allclose(don(k, 270), (.65, .2, .3, .1))

    def test_lisans(self):
        r = dict(Author="örnek", Title="a,b", License=LISANS, AuthorProfileURL="",
                 OriginalLandingURL="https://example.org/1", Rotation="90.0")
        self.assertEqual(bilgi(r)[0], 90)
        for alan, deger in (("License", LISANS+"x"), ("Author", " "), ("OriginalLandingURL", ""),
                            ("Rotation", "45")):
            self.assertIsNone(bilgi({**r, alan: deger}))

    def test_yas(self):
        k, h, m = adresler("test")
        bas = b"ImageID,Source,LabelName,Confidence"
        kutu = bas+b",XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside\n"
        kutu += b"".join(str(i).encode()+b",x,p,1,0,1,0,1,0,0,0,0,0\n" for i in range(5))
        kutu += b"0,x,g,1,0,1,0,1,0,0,0,1,0\n"
        dosya = {k: kutu, h: bas+b"\n1,x,b,1.0\n2,x,b,0.0\n", m: bas+b"\n3,x,t,0.01\n4,x,a,0.8\n"}
        isim = {b"p": "Person", b"g": "Girl", b"b": "Boy", b"t": "Toddler", b"a": "Adolescent"}
        d = tara(lambda ad: io.BytesIO(dosya[ad]), "test", isim, defaultdict(set))
        self.assertEqual(set(d), {"2"})

    def test_hiyerarsi(self):
        ust = defaultdict(set, Man={"Person"}, Car={"Vehicle"}, Van={"Vehicle", "Car"})
        for c in ("Truck", "Taxi", "Limousine", "Bicycle", "Bus", "Motorcycle", "Ambulance"):
            ust[c].add("Vehicle")
        a = b"1,0,.4,.2,.6,0,0,0,0,0"
        b = b"1,.01,.4,.2,.6,0,0,0,0,0"
        ham = [("Person", a), ("Man", b), ("Human face", b)]
        z = kutular((ham, {"Man"}, {"Vehicle"}, False), ust, 0)
        self.assertTrue(z["tam"])
        self.assertEqual(len(z["kutu"]), 1)
        self.assertEqual(len(z["gizli"]), 1)
        self.assertFalse(kutular((ham, {"Man"}, {"Car"}, False), ust, 0)["tam"])
        self.assertIsNone(kutular((ham, {"Man", "Car"}, set(), False), ust, 0))
        self.assertIsNone(kutular((ham, {"Man"}, {"Person"}, False), ust, 0))
        ham += [("Van", a), ("Car", b), ("Truck", b"1,.5,1,.5,1,0,0,1,0,0"),
                ("Bus", b"1,.1,.5,.2,.4,0,0,0,1,0")]
        z = kutular((ham, {"Person", "Car", "Truck"}, set(), True), ust, 90)
        self.assertTrue(z["tam"])
        self.assertEqual(len(z["kutu"]), 2)
        self.assertEqual(len(z["grup"]), 1)

    def test_isik(self):
        for ton, sonuc in ((65, True), (66, False), (160, False)):
            self.assertEqual(parlaklik(np.full((20, 20, 3), ton, np.uint8))[1], sonuc)
        self.assertIn("red", isle({}, b"", False)[0])

    def test_kopya(self):
        k = Kopyalar()
        def ekle(a, b, x, y):
            return k.ekle(dict(kaynak_sha256=a, sha256=b, iz=x, son_iz=y))
        self.assertTrue(ekle("a", "b", 0, 0))
        self.assertFalse(ekle("a", "c", 255, 255))
        self.assertFalse(ekle("c", "d", 63, 255))
        self.assertFalse(ekle("c", "d", 255, 63))
        self.assertTrue(ekle("c", "d", 127, 127))

    def test_sira(self):
        aday = [dict(sinif=[i%2] if i < 160 else [], ad=str(i), gece=i%3 == 0,
                     parlaklik=i%55) for i in range(200)]
        sira = sirala(aday)
        self.assertEqual(len(sira), 192)
        self.assertEqual(sira, sirala(aday[::-1]))
        self.assertGreaterEqual(min(sum(c in r["sinif"] for r in sira[:130])
                                    for c in (0, 1)), 54)


if __name__ == "__main__":
    unittest.main()
