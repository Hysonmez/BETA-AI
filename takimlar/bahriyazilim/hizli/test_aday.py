"""Aday testleri. Ölçüt, aynı süreçte çalışan değiştirilmemiş Candidate ile bit düzeyinde eşitliktir."""
import unittest
import warnings
import numpy as np
from aday import Aday, ozellik
from src.predict09 import Candidate
from src.features09 import features
from src.evaluate10 import ROOT, UNSEEN, segment, measure, choose
from src.mission10 import Planner


def sonuc(model, g, kati=False):
    """Bir çağrının gözlenebilir sonucu: tür, biçim ve baytlar ya da hata türü ile iletisi."""
    with warnings.catch_warnings(), np.errstate(all='raise' if kati else 'ignore'):
        warnings.simplefilter('error' if kati else 'ignore')
        try:
            y, s = model.scores(g)
        except Exception as hata:
            return 'hata', type(hata).__name__, str(hata)
    return 'tamam', type(y).__name__, y.dtype.str, y.shape, y.tobytes(), type(s).__name__, s


class Sayac:
    """ONNX oturumunu sarar, her run çağrısının girdi türünü ve biçimini kaydeder."""
    def __init__(self, oturum):
        self.oturum, self.girdiler = oturum, []

    def run(self, adlar, besleme, *ek):
        self.girdiler.append({k: (v.dtype.str, v.shape) for k, v in besleme.items()})
        return self.oturum.run(adlar, besleme, *ek)

    def __getattr__(self, ad):
        return getattr(self.oturum, ad)


class Izle:
    """Forecast nesnesini sarar, referans yolun kaç kez çağrıldığını sayar."""
    def __init__(self, tahmin):
        self.tahmin, self.cagri = tahmin, 0

    def __call__(self, g):
        self.cagri += 1
        return self.tahmin(g)

    def __getattr__(self, ad):
        return getattr(self.tahmin, ad)


class TestAday(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = Candidate()
        cls.aday = Aday()
        cls.veri = segment(ROOT/'test-seti', UNSEEN[0])
        cls.kayit = cls.veri[2]                       # 400 x 29 x 3 float32
        cls.a = cls.kayit[5, :20].copy()
        cls.b = cls.kayit[211, 4:24].copy()
        cls.sifir = np.zeros((20, 3), 'f')

    def esit(self, g, model=None, kati=False):
        beklenen = sonuc(self.ref, g, kati)
        self.assertEqual(sonuc(model or self.aday, g, kati), beklenen)
        return beklenen

    def yapay(self):
        rng = np.random.default_rng(20261220)
        dar = rng.normal(size=(300, 20, 3)) * 10**rng.uniform(-2, 1, size=(300, 1, 1))
        genis = rng.normal(size=(200, 20, 3)) * 10**rng.uniform(-30, 18, size=(200, 1, 1))
        seyrek = rng.normal(size=(100, 20, 3))
        seyrek[rng.random(seyrek.shape) < .5] = 0
        seyrek[rng.random(seyrek.shape) < .2] = -0.
        tam = np.round(rng.normal(size=(100, 20, 3)) * 3)
        return np.concatenate([dar, genis, seyrek, tam]).astype('f')

    def test_arayuz(self):
        self.assertTrue(issubclass(Aday, Candidate))
        self.assertEqual(self.aday.cfg, self.ref.cfg)
        self.assertEqual(self.aday.motor, 'cpu')
        self.assertEqual((self.aday.hizli, self.aday.neden), (True, ''))
        y, s = self.aday.scores(self.a)
        self.assertIs(type(y), np.ndarray)
        self.assertEqual((y.dtype, y.shape, type(s)), (np.dtype('float32'), (10,), float))
        for j in (0, 3, 9):
            self.assertEqual(self.aday.choose(self.b, j), self.ref.choose(self.b, j))
        with self.assertRaises(ValueError):
            self.aday.choose(self.b, 10)

    def test_bozuk_girdi(self):
        a = self.a
        def degis(i, j, v):
            g = a.copy()
            g[i, j] = v
            return g
        nan_tek, inf_tek = degis(7, 1, np.nan), degis(0, 0, np.inf)
        nan_tum, tasma = np.full((20, 3), np.nan, 'f'), np.full((20, 3), 3e38, 'f')
        hatali = [nan_tum, nan_tek, inf_tek, degis(19, 2, -np.inf),
                  a[:19], np.zeros((21, 3), 'f'), np.zeros((20, 2), 'f'), np.zeros((20, 4), 'f'), a[None],
                  np.zeros((2, 20, 3), 'f'), a[..., None], a.ravel(), np.zeros((0, 3), 'f'), np.float32(1),
                  None, 'gecmis', [[0., 0., 0.]] * 19, np.array([[None] * 3] * 20, dtype=object),
                  tasma, np.full((20, 3), 1.5e19, 'f'), np.full((20, 3), 1e300),
                  nan_tek.astype('d'), nan_tek.tolist()]
        for g in hatali:
            beklenen = self.esit(g)
            self.assertEqual(beklenen[0], 'hata')
            self.assertIn(beklenen[1], ('ValueError', 'TypeError'))
            self.assertEqual(self.esit(a)[0], 'tamam')      # hatadan sonra durum bozulmaz
        class Alt(np.ndarray):
            pass
        salt = a.copy()
        salt.flags.writeable = False
        gecerli = [a.tolist(), tuple(map(tuple, a.tolist())), a.astype('d'), a.astype('e'), a.astype('>f4'),
                   np.round(a * 100).astype('i8'), a > 0, np.concatenate([a, a]).reshape(40, 3)[::2], a[::-1],
                   a[:, ::-1], np.asfortranarray(a), salt, a.view(Alt)]
        for g in gecerli:
            self.assertEqual(self.esit(g)[0], 'tamam')
        # Uyarılar ve kayan nokta bayrakları hataya çevrildiğinde de sonuç ve hata aynı kalır.
        for g in (a, self.b, self.sifir, nan_tum, inf_tek, tasma, np.full((20, 3), 1e-30, 'f')):
            self.esit(g, kati=True)
        def plan(model, g, j):
            with warnings.catch_warnings(), np.errstate(all='ignore'):
                warnings.simplefilter('ignore')
                try:
                    return Planner(model).evaluate(g, j)
                except Exception as hata:
                    return type(hata).__name__, str(hata)
        for g in (nan_tek, inf_tek, tasma, a[:19]):         # planlayıcıdan aynı hata ya da aynı karar çıkar
            self.assertEqual(plan(self.aday, g, 9), plan(self.ref, g, 9))
        ariza = np.full((20, 3), 1.5e19, 'f')               # ölçek taşar, son blok sakin: model arızası yolu
        ariza[-1] = .1, -.05, .02
        for j in (0, 9):
            r = plan(self.aday, ariza, j)
            self.assertEqual(r, plan(self.ref, ariza, j))
            self.assertEqual((r['state'], r['fallback'], r['decision'], r['cause']),
                             ('selected', True, 'temkinli', 'model_fault'))

    def test_sifir_hareket(self):
        self.assertEqual(self.esit(self.sifir)[0], 'tamam')
        y, s = self.aday.scores(self.sifir)
        self.assertEqual(s, float(np.sqrt(np.float32(.04))))
        self.assertTrue(np.isfinite(y).all() and (y >= 0).all() and y.shape == (10,))
        for g in (-self.sifir, np.zeros((20, 3)), np.tile(np.array([.3, -.2, .1], 'f'), (20, 1)),
                  np.full((20, 3), 1e-30, 'f'), np.full((20, 3), 1e-45, 'f')):
            self.assertEqual(self.esit(g)[0], 'tamam')
        x, _ = ozellik(self.sifir)
        self.assertTrue((x[0][:, [0, 2, 3, 4, 5, 6, 7, 8, 9]] == 0).all())
        olaylar = []
        for model in (self.ref, self.aday):                # hareketsiz akışta aynı olaylar
            p = Planner(model)
            olaylar.append([p.push(i * .1, [0, 0, 0], 0.) for i in range(80)])
        self.assertEqual(olaylar[0], olaylar[1])
        self.assertIn('selected', [r['state'] for r in olaylar[1]])

    def test_ardisik_farkli_ornekler(self):
        a, b = self.a, self.b
        sira = [self.sifir, a, b, a * 200, b * np.float32(1e-4), a, self.sifir, b,
                a.astype('d'), a, self.kayit[77, 9:29], b]
        uzun = Aday()
        ilk = [sonuc(uzun, g) for g in sira]
        self.assertEqual(ilk, [sonuc(self.ref, g) for g in sira])
        self.assertEqual(ilk, [sonuc(Aday(), g) for g in sira])       # önceki çağrılardan bağımsız
        self.assertEqual(ilk[1], ilk[5])
        self.assertEqual(ilk[1], ilk[8])
        self.assertEqual(ilk[1], ilk[9])
        self.assertEqual(ilk[2], ilk[7])
        self.assertEqual(ilk[0], ilk[6])
        self.assertEqual(len({r[4] for r in ilk}), 6)                 # altı farklı girdi, altı farklı çıktı
        for i in range(20):                                           # kayan pencereler, akış sırası
            for j in range(10):
                self.esit(self.kayit[i, j:j + 20], uzun)
        self.assertEqual(sonuc(uzun, a), ilk[1])

    def test_cikti_bellegi(self):
        a, b = self.a.copy(), self.b.copy()
        girdi = a.tobytes()
        y1, _ = self.aday.scores(a)
        ilk = y1.tobytes()
        y2, _ = self.aday.scores(b)
        y3, _ = self.aday.scores(a)
        self.assertFalse(np.shares_memory(y1, y2) or np.shares_memory(y1, y3) or np.shares_memory(y1, a))
        self.assertEqual(y3.tobytes(), ilk)
        for g in (self.sifir, b * 500, np.full((20, 3), np.nan, 'f'), a[:19], b):
            sonuc(self.aday, g)
        self.assertEqual(y1.tobytes(), ilk)                           # eski çıktı sonraki çağrılarla değişmez
        self.assertEqual(a.tobytes(), girdi)                          # girdiye yazılmaz
        y1[:] = -1                                                    # çağıran eski çıktıyı bozsa da
        self.assertEqual(self.esit(a)[4], ilk)
        self.assertEqual(self.esit(b)[4], y2.tobytes())
        buyuk = np.concatenate([np.full((5, 3), 9e5, 'f'), a, np.full((5, 3), -9e5, 'f')])
        self.assertEqual(sonuc(self.aday, buyuk[5:25])[4], ilk)

    def test_sayisal_esdegerlik(self):
        pencereler = [self.kayit[i, j:j + 20] for i in range(0, 400, 7) for j in range(10)] + list(self.yapay())
        tamam = 0
        for g in pencereler:
            tamam += self.esit(g)[0] == 'tamam'
            x, s = ozellik(g)
            xr, sr = features(g[None])
            self.assertEqual((x.dtype, x.shape, x.tobytes()), (xr.dtype, xr.shape, xr.tobytes()))
            self.assertEqual((s.dtype, s.shape, s.tobytes()), (sr.dtype, sr.shape, sr.tobytes()))
        self.assertEqual((len(pencereler), tamam), (1280, 1280))

    def test_tek_calistirma_onbellek_yok(self):
        aday = Aday()
        sayac = aday.forecast.nets['gru'] = Sayac(aday.forecast.nets['gru'])
        for g in (self.a, self.a, self.b, self.a, self.a.astype('d')):
            self.assertEqual(self.esit(g, aday)[0], 'tamam')
        # Aynı girdi tekrarlansa da her çağrı modeli bir kez ve tek pencereyle çalıştırır.
        self.assertEqual(sayac.girdiler, [{'x': (np.dtype('f').str, (1, 20, 10))}] * 5)

    def test_hizli_yol_ve_devir(self):
        aday = Aday()
        izle = aday.forecast = Izle(aday.forecast)
        for g in (self.a, self.b, self.sifir, self.a.astype('d'), self.a[::-1], self.a * 1e4):
            self.assertEqual(self.esit(g, aday)[0], 'tamam')
        self.assertEqual(izle.cagri, 0)                               # olağan girdide referans yol çağrılmaz
        devir = [np.full((20, 3), np.nan, 'f'), self.a[:19], self.a.tolist(), np.round(self.a).astype('i4'),
                 np.full((20, 3), 3e38, 'f')]
        for k, g in enumerate(devir, 1):
            self.esit(g, aday)
            self.assertEqual(izle.cagri, k)                           # olağan dışı girdi referans yola gider

    def test_gelecek_veri_yok(self):
        blok = self.kayit[3].copy()                                   # 29 satır: 20 geçmiş, 9 sonraki
        once = sonuc(self.aday, blok[:20])
        blok[20:] = 1e6                                               # sonraki satırlar değişse de aynı
        self.assertEqual(sonuc(self.aday, blok[:20]), once)
        self.assertEqual(once, sonuc(self.ref, self.kayit[3, :20]))
        h = self.kayit[0]
        secim = choose(Planner(self.aday), h)
        self.assertEqual(secim, choose(Planner(self.aday), h[:20 + secim['slot']]))
        self.assertEqual(secim, choose(Planner(self.ref), h))

    def test_karar_esitligi(self):
        kesit = tuple(x[:60] for x in self.veri)
        satirlar = [measure(m, 'later-' + UNSEEN[0], kesit) for m in (self.ref, self.aday)]
        def sade(r):
            return {k: v for k, v in r.items() if k != 'ms'}
        self.assertEqual([sade(r) for r in satirlar[0]], [sade(r) for r in satirlar[1]])
        self.assertEqual(len(satirlar[1]), 60)
        self.assertGreater(len({r['slot'] for r in satirlar[1]}), 1)

    def test_diger_ayar_devri(self):
        for agirlik in ({'gru': .5, 'linear': .5}, {'gru': 2.0}):
            ayar = dict(self.ref.cfg, weights=agirlik)
            aday, ref = Aday(ayar), Candidate(ayar)
            self.assertFalse(aday.hizli)
            self.assertTrue(aday.neden)
            for g in (self.a, self.b, self.sifir):
                self.assertEqual(sonuc(aday, g), sonuc(ref, g))
        aday = Aday()                                                 # ayar sonradan değişirse de referans yol
        aday.cfg = dict(aday.cfg, weights={'gru': 2.0})
        self.assertEqual(sonuc(aday, self.a), sonuc(Candidate(aday.cfg), self.a))
        self.assertNotEqual(sonuc(aday, self.a), sonuc(self.aday, self.a))


if __name__ == '__main__':
    unittest.main()
