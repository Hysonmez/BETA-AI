"""Ek hata, durum ve eşzamanlılık sınamaları."""
from concurrent.futures import ThreadPoolExecutor
import unittest
import numpy as np
from aday import Aday
from birlesik import Birlesik
from src.mission10 import Planner
from src.predict09 import Candidate as Referans
import test_hizli


class BirlesikTest(test_hizli.FastTests):
    @classmethod
    def setUpClass(cls):
        cls.slow, cls.fast = Referans(), Birlesik()


class TekAriza:
    """İlk çağrıda bozuk, varsa ikinci çağrıda gerçek geçerli sonuç."""
    def __init__(self, net, shape=(1, 10)):
        self.net, self.shape, self.n = net, shape, 0

    def run(self, *args, **kw):
        self.n += 1
        if self.n == 1:
            return [np.full(self.shape, np.nan, 'f')]
        return self.net.run(*args, **kw)


def ariza():
    g = np.zeros((20, 3), dtype='f')
    a = Aday()
    if not a.hizli:
        raise RuntimeError(a.neden)
    sim = a.forecast.nets['gru'] = TekAriza(a.forecast.nets['gru'])
    row = Planner(a).evaluate(g, 9)
    return dict(calls=sim.n, decision=row['decision'], fallback=row['fallback'], cause=row['cause'])


class SinirTest(unittest.TestCase):
    def test_ilk_cevap_bozuk(self):
        # Beklenen tanı, değişmemiş gelen koddaki tekrar çıkarımı belgeler.
        a = ariza()
        self.assertEqual(a['calls'], 2)
        self.assertFalse(a['fallback'])

    def test_kismi_yazma(self):
        for n in (0, 1, 9):
            model = Birlesik()
            model.scores(np.zeros((20, 3), 'f'))
            class Kismi:
                calls = 0
                def run_with_iobinding(self, binding):
                    self.calls += 1
                    model._y[0, :n] = 0
            model._net = Kismi()
            r = Planner(model).evaluate(np.zeros((20, 3), 'f'), 9)
            self.assertEqual(model._net.calls, 1)
            self.assertEqual((r['fallback'], r['cause'], r['decision']), (True, 'model_fault', 'temkinli'))

    def test_nan_sonrasi_kurtarma(self):
        model = Birlesik()
        g = np.zeros((20, 3), 'f')
        net = model._net
        class Ariza:
            def run_with_iobinding(self, binding):
                model._y[:] = 0
                model._y[0, 4] = np.inf
        model._net = Ariza()
        with self.assertRaises(ValueError):
            model.scores(g)
        model._net = net
        np.testing.assert_array_equal(model.scores(g)[0], Referans().scores(g)[0])

    def test_kilit_ve_salt_okunur(self):
        gs = np.random.default_rng(13).normal(size=(256, 20, 3)).astype('f')
        gs.flags.writeable = False
        ref = Referans()
        expected = [ref.scores(x) for x in gs]
        for m in (Aday(), Birlesik()):
            with ThreadPoolExecutor(4) as pool:
                got = list(pool.map(m.scores, gs))
            for (a, b), (x, y) in zip(expected, got):
                self.assertEqual((a.tobytes(), b), (x.tobytes(), y))

    def test_agirlik(self):
        m = Birlesik()
        m.cfg = dict(m.cfg, weights={'gru': 2.})
        with self.assertRaises(ValueError):
            m.scores(np.zeros((20, 3)))

if __name__ == '__main__':
    unittest.main()
