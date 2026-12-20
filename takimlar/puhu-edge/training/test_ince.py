"""Küçük CPU sınamaları."""
import os
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch import nn

import ince_ayar as I
import ortak_ince as O
import ogretmen
import ti_modeli
import veri_genislet as V
import modeller
from degerlendir_ablasyon import coz
from disa_aktar import disa_aktar


def ornek(kok):
    satir = []
    for i in range(2):
        im = np.zeros((320, 640, 3), np.uint8)
        im[80:240, 160:480, 2] = 255
        for bolum in ("train", "val"):
            k = kok / bolum
            for ad in ("goruntuler", "etiketler"):
                (k/ad).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(k/f"goruntuler/{i}.jpg"), im)
            (k/f"etiketler/{i}.txt").write_text(f"{i} .5 .5 .5 .5")
        satir.append(dict(ad=str(i), split="train", isik=i, tam=i, grup=[[0,.1,.1,.1,.1]]))
    (kok/"manifest.json").write_text(json.dumps(satir))
    q = {"0": dict(etiket=[[0,.3,.3,.1,.1,.8]], yoksay=[[.8,.8,.1,.1]])}
    (kok/"yalanci.json").write_text(json.dumps(q))


class Kucuk(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.AvgPool2d(8), nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4))
        self.head = nn.Module()
        self.head.cls_preds = nn.Conv2d(4, 2, 1)
        self.kutu = nn.Conv2d(4, 5, 1)
        nn.init.constant_(self.kutu.bias[4:], -4)

    def forward(self, x):
        z = self.backbone(x)
        return (torch.cat((self.kutu(z), self.head.cls_preds(z)), 1),)


class AktarimSinama(unittest.TestCase):
    def test_ti(self):
        with TemporaryDirectory(dir=".") as k:
            yol = Path(k)/"ti.pth"
            yol.write_bytes(b"bozuk")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                ti_modeli.kur(yol)
        once = modeller.Algilayici.boyut
        ag = ti_modeli.Algilayici()
        self.assertEqual(modeller.Algilayici.boyut, once)
        self.assertIsInstance(ag.backbone.backbone.stem[0].etkin, nn.Identity)
        self.assertTrue(all(isinstance(m.etkin, nn.ReLU) for m in ti_modeli.govde(ag)[1:]))

    def test_ortak_aktar(self):
        with TemporaryDirectory(dir=".") as k:
            kok = Path(k)
            yol = kok/"en_iyi_ortak.pt"
            torch.save(dict(ema=ti_modeli.Algilayici().state_dict(),
                            kazanc=modeller.Kazanc().state_dict()), yol)
            disa_aktar(kok, yol)
            self.assertTrue((kok/"gain_net.onnx").is_file())
            self.assertTrue((kok/"detector.onnx").is_file())
            rapor = V.oku(kok/"onnx.json")
            self.assertEqual(rapor["secim"], "ortak")
            self.assertAlmostEqual(rapor["algilayici"]["GMAC"], 13.3, places=1)

    def test_ogretmen(self):
        t = torch.zeros(5, 85)
        t[:, :5] = torch.tensor([[x, 50, 10, 10, 1] for x in (10, 10, 30, 50, 70)])
        t[range(5), [6, 12, 5, 5, 7]] = torch.tensor([.9, .8, .4, .9, .9])
        tahmin = ogretmen.son(t, .15)
        self.assertEqual(len(tahmin), 4)
        y = np.array([[0, .5, .5, .1, .1]])
        ek = ogretmen.ayikla(tahmin, (100, 100), y, [[0, .7, .5, .2, .2]])
        np.testing.assert_allclose(ek["etiket"], [[1, .1, .5, .1, .1, .9]])
        np.testing.assert_allclose(ek["yoksay"], [[.3, .5, .1, .1]])
        self.assertEqual(ogretmen.son(t*0).shape, (0, 6))

    def test_genislet(self):
        with TemporaryDirectory(dir=".") as k:
            kok = Path(k)
            ornek(kok)
            kayit = [dict(ad=ad, yazar=[ad], split=ad, kaynak_sha256=ad, sha256=ad,
                          iz=0, son_iz=0) for ad in ("test", "val")]
            V.yaz(kok/"tum.json", kayit)
            V.yaz(kok/"manifest.json", kayit[1:])
            liste = [dict(ad=str(i), yazar=[ad], gece=True, tam=False, grup=[], aci=0,
                          kaynak="train", kutu=[(1, .5, .5, .2, .2)])
                     for i, ad in enumerate(("test", "val", "a", "b"), 2)]
            im = np.random.default_rng(42).integers(0, 64, (240, 320, 3), dtype=np.uint8)
            jpg = cv2.imencode(".jpg", im)[1].tobytes()
            with patch.object(V, "kayitlar", return_value=liste) as oku, \
                    patch.object(V, "piksel", return_value=jpg) as indir:
                V.genislet(kok, kok, 1, kok/"tum.json", isci=1)
            oku.assert_called_once_with(kok, "train", 67)
            self.assertEqual(indir.call_count, 2)
            sonuc = V.oku(kok/"manifest.json")
            self.assertEqual([r["ad"] for r in sonuc], ["val", "4"])
            self.assertEqual(sonuc[1]["etiket_sha256"], V.ozet(kok/"train/etiketler/4.txt"))


class Sinama(unittest.TestCase):
    def setUp(self):
        I.tohumla(42)

    def test_ac_esle(self):
        p = [torch.randn(1, 7, n, n, requires_grad=True) for n in (8, 4, 2)]
        v, b, g = I.ac(p)
        np.testing.assert_allclose(b.detach(), coz([a.detach() for a in p])[..., :4], rtol=1e-6)
        y = np.array([[0, 23, 21, 15, 17, 1], [0, 23, 21, 15, 17, 1],
                      [1, 63, 63, 2, 2, .7]], np.float32)
        a, j = I.simota(v[0], b[0], g, torch.from_numpy(y))
        self.assertEqual(set(j.tolist()), {0, 1, 2})
        self.assertEqual(len(a), len(a.unique()))
        I.kayip(p, [y], True).backward()
        grad = torch.cat([q.grad.flatten(2) for q in p], 2)
        self.assertTrue(grad.isfinite().all() and (grad.abs().sum(2) > 0).all())

    def test_yoksay(self):
        p = torch.zeros(1, 7, 4, 4, requires_grad=True)
        y = np.array([[-1, 8, 8, 2, 2, 0], [-1, 16, 16, 10, 10, 0]], np.float32)
        I.kayip([p], [y]).backward()
        self.assertEqual(p.grad[0, 4, 1, 1], 0)
        self.assertEqual(p.grad[0, 4, 2, 2], 0)
        self.assertGreater(p.grad[0, 4, 0, 0], 0)
        p.grad = None
        y = np.vstack((y, np.array([[1, 16, 16, 8, 8, .7]], np.float32)))
        I.kayip([p], [y]).backward()
        self.assertAlmostEqual(p.grad[0, 4, 2, 2].item(), -.35)

    def test_geometri(self):
        im = np.zeros((100, 200, 3), np.uint8)
        im[20:80, 20:80, 2] = 255
        y = np.array([[1, .25, .5, .3, .6, 1]], np.float32)
        for x, t, s, cevir in [(-60, -20, 2, False), (320, 320, .5, True), (0, 0, 1, True)]:
            a = np.zeros((640, 640, 3), np.uint8)
            e, _ = I.yerlestir(a, cv2.resize(im, None, fx=s, fy=s), y, x, t, cevir)
            u, v = np.where(a[..., 2] > 127)
            l, r, b, h = v.min(), v.max()+1, u.min(), u.max()+1
            np.testing.assert_allclose(e[0, 1:5], [(l+r)/2, (b+h)/2, r-l, h-b], atol=.01)
        e, _ = I.yerlestir(a, im, y, -75, 0, False)
        self.assertEqual(e[0, 0], -1)

    def test_mozaik(self):
        with TemporaryDirectory(dir=".") as k:
            ornek(Path(k))
            veri = I.Veri(Path(k), 1, titret=0)
            self.assertEqual(veri.agirlik, [1, 3])
            with patch.object(I, "renk", side_effect=lambda im, _: im), patch.object(I, "bulanik_ornek"):
                x, hw, y = veri[1]
                self.assertEqual(hw.tolist(), [640, 640])
                maske = np.zeros((640, 640), bool)
                for c, a, b, w, h, agirlik in y:
                    if agirlik == 1:  # Kırpılıp yoksayılan parçalar da kırmızı.
                        maske[round(b-h/2):round(b+h/2), round(a-w/2):round(a+w/2)] = True
                kirmizi = x[0].numpy() > 180
                self.assertGreater((kirmizi & maske).sum()/(kirmizi | maske).sum(), .97)
                x, hw, y = veri[0, 42, True, float("inf")]
                self.assertEqual(hw.tolist(), [320, 640])
                self.assertTrue((x[:, 320:] == 114).all())
                np.testing.assert_allclose(y[:, 5], [1, .7, 0, 0])

    def test_ogren(self):
        x = torch.zeros(2, 3, 64, 64)
        x[0, 0, 16:24, 16:24] = x[1, 1, 40:48, 40:48] = 1
        y = [np.array([[i, a, a, 8, 8, 1]], np.float32) for i, a in enumerate((16, 40))]
        m = Kucuk()
        opt = torch.optim.Adam(m.parameters(), lr=.025)
        kayiplar = []
        for _ in range(35):
            opt.zero_grad()
            hata = I.kayip(m(x), y, True)
            kayiplar.append(hata.item())
            hata.backward()
            opt.step()
        self.assertLess(np.mean(kayiplar[-5:]), .7*np.mean(kayiplar[:5]))

    def test_devam(self):
        gecici = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(gecici.cleanup)
        with patch.object(I, "kur", lambda _: Kucuk()):
            self.addCleanup(os.chdir, Path.cwd())
            os.chdir(gecici.name)
            ornek(Path("."))
            torch.save({"kazanc": I.Kazanc().state_dict()}, "g.pt")
            a = I.secenekler([".", "--isci", "0", "--parti", "2", "--donem", "1",
                              "--isinma", "1", "--kazanc", "g.pt"])
            I.egit(a)
            def durum():
                return torch.load("son.pt", weights_only=True)
            self.assertEqual(durum()["model"]["backbone.2.num_batches_tracked"], 0)
            a.devam, a.donem = True, 2
            I.egit(a)
            d = durum()
            self.assertEqual((d["epoch"], d["adim"]), (2, 2))
            self.assertEqual(d["ema"]["backbone.2.num_batches_tracked"], 1)
            self.assertEqual(torch.load("en_iyi.pt", weights_only=True)["best"], d["best"])


class OrtakSinama(unittest.TestCase):
    def setUp(self):
        I.tohumla(42)
        self.a = O.secenekler([".", "--isci", "0", "--parti", "2", "--donem", "1",
                              "--kazanc", "g.pt", "--iyilestir", "1", "--karanlik", "1"])

    def test_karart(self):
        x = torch.full((4, 3, 32, 32), .8)
        m = torch.ones_like(x[:, :1], dtype=torch.bool)
        m[:, :, 24:] = False
        z = O.karart(x, m)
        self.assertTrue(torch.equal(z[:, :, 24:], x[:, :, 24:]))
        q = z[:, :, :24]*255
        self.assertTrue(torch.equal(q, q.round()))
        self.assertLess(q.mean(), 160)
        self.assertGreater(q.mean((1, 2, 3)).std(), 1)
        l = x.pow(2.2)*.25
        torch.manual_seed(1)
        t = (l+torch.randn_like(l)*(.002+.012*l.sqrt())).clamp(0, 1)
        beklenen = torch.where(m, (t.pow(1/2.2)*255).round()/255, x)
        self.assertTrue(torch.equal(O.karart(x, m, .25, torch.Generator().manual_seed(1)), beklenen))

    def test_karisik(self):
        ag = Kucuk().eval().requires_grad_(False)
        g = nn.Sequential(nn.Conv2d(3, 3, 1), nn.Upsample(scale_factor=4))
        nn.init.zeros_(g[0].weight)
        nn.init.constant_(g[0].bias, 4.)
        x = torch.rand(2, 3, 64, 64)*.2
        m = torch.ones_like(x[:, :1], dtype=torch.bool)
        m[:, :, 32:] = False
        y = [np.array([[0, 16, 16, 8, 8, 1]], np.float32)]*2
        self.a.alfa = 0.
        z = x.clone()
        z[1, :, :32] *= 4
        beklenen = I.kayip(ag(z), y)
        hata = O.ortak_kayip(ag, g, x, m, y, torch.tensor([1]), self.a)
        torch.testing.assert_close(hata, beklenen+.025)
        self.a.ceza = 0.
        O.ortak_kayip(ag, g, x, m, y, torch.tensor([1]), self.a).backward()
        self.assertGreater(g[0].weight.grad.abs().sum(), 0)
        self.assertTrue(all(p.grad is None for p in ag.parameters()))
        ag.requires_grad_(True)
        g.zero_grad()
        O.ortak_kayip(ag, g, x, m, y, torch.empty(0, dtype=torch.long), self.a).backward()
        self.assertIsNone(g[0].weight.grad)
        self.assertIsNotNone(ag.kutu.weight.grad)

    def test_dogrula(self):
        x = torch.full((2, 3, 640, 640), 200, dtype=torch.uint8)
        x[:, :, :320] = 51
        y = [np.array([[i, 16, 16, 8, 8]], np.float32) for i in range(2)]
        val = [(x, torch.tensor([[320, 640]]*2), y)]
        ag = Kucuk().eval()
        with torch.no_grad():
            ag.kutu.bias[4] = -20
        g = lambda t: torch.ones_like(x, dtype=torch.float32)
        scores = O.dogrula(ag, g, val, "cpu")
        self.assertEqual(scores, O.dogrula(ag, g, val, "cpu"))
        self.assertEqual(set(scores), {1, .25, .0625})
        for r in scores.values():
            self.assertEqual(r["ham"], r["iyi"])
        self.assertAlmostEqual(scores[1]["ham"]["parlaklik"], .2, places=5)

    def hazirla(self):
        k = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(k.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(k.name)
        ornek(Path("."))

    def test_devam(self):
        with patch.object(O, "Algilayici", Kucuk):
            self.hazirla()
            ag, g = Kucuk(), I.Kazanc()
            with torch.no_grad():
                ag.kutu.bias[4] = -12
            torch.save({"ema": ag.state_dict()}, "en_iyi.pt")
            torch.save({"kazanc": g.state_dict()}, "g.pt")
            a = self.a
            a.dondur = True
            O.egit(a)
            d = O.oku("son_ortak.pt")
            for ad, p in ag.state_dict().items():
                self.assertTrue(torch.equal(p, d["ema"][ad]))
                self.assertTrue(torch.equal(p, d["model"][ad]))
            self.assertFalse(torch.equal(g[4].bias, d["kazanc"]["4.bias"]))
            a.devam, a.donem = True, 2
            O.egit(a)
            d = O.oku("son_ortak.pt")
            self.assertEqual((d["epoch"], d["adim"]), (2, 2))
            self.assertEqual(d["og"]["state"][0]["step"], 2)
            self.assertEqual(d["kazanc"]["0.bn.num_batches_tracked"], 2)
            self.assertGreater(d["scores"][1]["iyi"]["parlaklik"], d["scores"][1]["ham"]["parlaklik"])

    def test_sure(self):
        self.hazirla()
        torch.save({"ema": Kucuk().state_dict()}, "en_iyi.pt")
        torch.save({"kazanc": I.Kazanc().state_dict()}, "g.pt")
        a = self.a
        a.dakika, a.ornek, a.donem, a.iyilestir = 1., 4, 3, 0.
        skor = {s: {"iyi": {"mAP50": .5}} for s in (1, .25, .0625)}
        with patch.object(O, "Algilayici", Kucuk), patch.object(O, "time") as saat, \
                patch.object(O, "dogrula", return_value=skor):
            saat.monotonic.side_effect = [0, 0, 30, 60, 61, 61]
            O.egit(a)
        d = O.oku("son_ortak.pt")
        self.assertEqual((d["epoch"], d["adim"], d["gecen"]), (1, 1, 61))
        self.assertFalse(d["og"]["state"])
        for grup in d["opt"]["param_groups"]:
            self.assertAlmostEqual(grup["lr"]/grup["temel"], .525)

    def test_secim(self):
        with patch.object(O, "Algilayici", Kucuk):
            self.hazirla()
            torch.save({"ema": Kucuk().state_dict()}, "en_iyi.pt")
            torch.save({"kazanc": I.Kazanc().state_dict()}, "g.pt")
            def puan(ham, iyi):
                return {s: dict(ham=dict(mAP50=ham), iyi=dict(mAP50=p))
                        for s, p in zip((1, .25, .0625), iyi)}
            once = puan(.9, [.8, .2, .2])
            sonra = puan(.3, [.7, .6, .5])
            with patch.object(O, "dogrula", side_effect=[once, sonra]):
                O.egit(self.a)
            d = O.oku("en_iyi_ortak.pt")
            self.assertAlmostEqual(d["best"], .6)
            self.assertEqual(d["scores"], sonra)
            self.assertEqual(d["ema"]["backbone.2.num_batches_tracked"], 1)
            self.assertEqual(d["kazanc"]["0.bn.num_batches_tracked"], 1)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
