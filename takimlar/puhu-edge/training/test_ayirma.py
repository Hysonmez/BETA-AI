"""Test ayrımı ve genişletme için yerel sınamalar."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from open_images import LISANS
import test_ayir as A
import veri_genislet as V
from veri_hazirla import oku, phash, yaz, yollar


def kayit(ad, yazar, bolum="train", iz=0):
    return dict(ad=ad, yazar=[yazar], split=bolum, iz=iz, son_iz=iz,
                kaynak_sha256=ad, sha256=ad, tam=True, grup=[], isik=0)


def aday(ad, kaynak="train"):
    return dict(ad=ad, kaynak=kaynak, aci=0, tam=True, gece=True, grup=[], gizli=[],
                yazar=[ad], kutu=[[1, .5, .5, .2, .2]],
                atif=["Örnek", "Başlık, gece", "https://example.org/"+ad, LISANS])


class Ayirma(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        self.kok = Path(tmp.name)
        self.h = self.kok/"havuz"
        self.m = self.kok/"manifest.json"
        self.s = self.kok/"secim.txt"
        self.t = self.kok/"takim"
        im = np.random.default_rng(67).integers(0, 60, (240, 320, 3), dtype=np.uint8)
        self.jpg = cv2.imencode(".jpg", im)[1].tobytes()
        self.iz = phash(cv2.imdecode(np.frombuffer(self.jpg, np.uint8), 1))

    def test_havuz(self):
        liste = [kayit("v", "v", "val"), kayit("a", "v", iz=65535),
                 kayit("b", "t", iz=65535), kayit("c", "c", iz=self.iz ^ 63),
                 kayit("d", "d", iz=3), kayit("e", "e", iz=65535),
                 kayit("f", "f", iz=65535), kayit("g", "g", iz=65535)]
        liste[-1].update(isik=1)
        del liste[-2]["yazar"]
        yaz(self.m, liste)
        kaynak = {"validation": [dict(aday("yasak", "validation"), yazar=["v"])],
                  "test": [aday("t", "test"), aday("k", "test")],
                  "train": [aday("f"), aday("g"), aday("yok")]}
        beyaz = cv2.imencode(".jpg", np.full((240, 320, 3), 255, np.uint8))[1].tobytes()
        with patch.object(A, "kayitlar", side_effect=lambda k, b, *a: kaynak[b]), \
                patch.object(V, "piksel", side_effect=[self.jpg, self.jpg, beyaz]) as al:
            A.havuz(self.m, self.kok, self.h, self.kok/"yeni")
        self.assertEqual([x.args[0]["ad"] for x in al.call_args_list], ["t", "k", "g"])
        self.assertEqual([r["ad"] for r in oku(self.h/"ayrilan.json")], ["t"])
        self.assertEqual(oku(self.m), liste)
        yeni = oku(self.kok/"yeni/manifest.json")
        self.assertEqual([r["ad"] for r in yeni], ["v", "e", "f", "g"])
        self.assertEqual(yeni[2]["yazar"], ["f"])
        self.assertTrue((self.h/"etiketler/t.txt").read_text().startswith("1 "))

    def test_kimlik_ve_kopya(self):
        # İkinci aday ilkine yakın. Üçüncü kare yalnız ikinciye yakın.
        korunan = [kayit("a", "a"), kayit("b", "b", iz=63)]
        liste = [kayit("a", "x", iz=65535), kayit("c", "c", iz=4095),
                 dict(kayit("d", "d", iz=65535), kaynak_sha256="b")]
        self.assertEqual(A.temizle(liste, korunan), [])

    def test_yazarsiz(self):
        yaz(self.m, [dict(kayit("x", "x"), yazar=[])])
        with patch.object(A, "kayitlar", return_value=[]), self.assertRaisesRegex(ValueError, "yazar"):
            A.havuz(self.m, self.kok, self.h, self.kok/"yeni")

    def test_sinir(self):
        ek = [aday(str(i)) for i in range(452)]
        liste = [kayit(r["ad"], r["ad"]) for r in ek]
        liste += [kayit("x"+str(i), "100" if i < 3 else "101") for i in range(7)]
        havuz = [aday("t", "test"), dict(aday("v", "validation"), kutu=[]),
                 aday("101"), aday("100"), dict(aday("bos"), kutu=[])]
        self.assertEqual([r["ad"] for r in A.ayir(liste, havuz)], ["t", "v", "100"])
        secim = A.ayir(liste, ek[::-1])
        beklenen = sorted(r["ad"] for r in ek if r["ad"] not in ("100", "101"))
        self.assertEqual([r["ad"] for r in secim], beklenen)
        secim = A.ayir(liste[:452], ek[::-1])
        self.assertEqual([r["ad"] for r in secim], sorted(r["ad"] for r in ek)[:450])

    def test_genislet(self):
        yaz(self.m, [kayit("v", "v", "val")])
        with patch.object(V, "kayitlar", side_effect=AssertionError), self.assertRaisesRegex(ValueError, "--ayrilan"):
            V.genislet(self.kok, self.kok, 1)
        yol = self.kok/"ayrilan.json"
        yaz(yol, [dict(aday("t"), iz=self.iz ^ 1, son_iz=self.iz, sha256="t", kaynak_sha256="t")])
        liste = [dict(aday("a"), yazar=["x", "t"]), dict(aday("b"), yazar=["v"]), aday("c")]
        with patch.object(V, "kayitlar", return_value=liste), patch.object(V, "piksel", return_value=self.jpg) as al:
            V.genislet(self.kok, self.kok, 1, ayrilan=yol)
        al.assert_called_once_with(liste[-1])
        self.assertEqual(len(oku(self.m)), 1)
        yaz(self.m, oku(self.m)+[kayit("d", "t")])
        with patch.object(V, "kayitlar", return_value=[]), self.assertRaisesRegex(ValueError, "yazar"):
            V.genislet(self.kok, self.kok, 1, ayrilan=yol)

    def test_yaz(self):
        r = aday("a")
        jpg, txt = yollar(self.h, "", "a")
        for p in (jpg, txt):
            p.parent.mkdir(parents=True)
        jpg.write_bytes(self.jpg)
        txt.write_text("")
        for secim, lisans, gizli, hata in [
                ("b", LISANS, [], "Ayrılmamış"), ("a\na", LISANS, [], "Yinelenen"),
                ("a", LISANS.replace("/by/", "/by-sa/"), [], "CC-BY"),
                ("a", LISANS, [[.5, .5, .1, .1]], "--gizli-incelendi")]:
            self.s.write_text(secim)
            r["atif"][-1] = lisans
            yaz(self.h/"ayrilan.json", [dict(r, gizli=gizli)])
            with self.assertRaisesRegex(ValueError, hata):
                A.yaz(self.h, self.s, self.t)
            self.assertFalse(self.t.exists())
        A.yaz(self.h, self.s, self.t, True)
        with self.assertRaisesRegex(ValueError, "boş değil"):
            A.yaz(self.h, self.s, self.t, True)
        self.assertEqual((self.t/"test-seti/goruntuler/a.jpg").read_bytes(), self.jpg)
        with (self.t/"docs/atif.csv").open() as f:
            self.assertEqual(next(csv.DictReader(f))["başlık"], "Başlık, gece")
