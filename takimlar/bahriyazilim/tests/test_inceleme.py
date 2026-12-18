"""Bağımsız inceleme karşı testleri: eşik sınırı, yarım satır sapması, döngü anlamı ve telemetri kilidi."""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'training'))
from aqua import Detector  # noqa: E402
from dogrulama import BoundaryTracker  # noqa: E402
from goruntu_egilim import rgb  # noqa: E402
from takip import Tracker  # noqa: E402
from telemetri import Feed  # noqa: E402


class ThresholdBoundary(unittest.TestCase):
    """Eşik değiştirilmeden 11,9 / 12,0 / 12,1 cm sabit platolar."""
    @classmethod
    def setUpClass(cls):
        cls.det = Detector('cpu')

    def plateau(self, level, frames=30):
        tr = BoundaryTracker(12)
        raw, states = [], []
        for i in range(frames):
            t = i/5
            v, s, m = self.det.measure(rgb(t, level, False), 16)
            raw.append(v)
            states.append(tr.update(t, v, s, m)['state'])
        return raw, states

    def test_no_half_row_bias(self):
        for level in (11.8, 12.0, 12.2):
            raw, _ = self.plateau(level, 10)
            self.assertLess(abs(np.mean(raw)-level), .03, level)

    def test_exact_threshold_is_reported(self):
        self.assertIn('limit', self.plateau(12.0)[1])
        self.assertIn('limit', self.plateau(12.1)[1])

    def test_below_threshold_is_quiet(self):
        self.assertNotIn('limit', self.plateau(11.9)[1])


class SharedPrefix(unittest.TestCase):
    """Aynı önekli iki dizide nedensel izleyici ayrışmadan önce aynı kararı vermek zorundadır."""
    def run_pair(self, cycles):
        starts = [i*9.0 for i in range(7)]
        def fill(t, n):
            return 5+sum(min(1., max(0., (t-s)/2)) for s in starts[:n])
        first = []
        for n in (7, 6):
            tr = Tracker(12)
            tr.forecast_cycles = cycles
            hit = None
            for i in range(int((starts[-1]+2)*5)):
                t = i/5
                if tr.update(t, fill(t, n))['state'] == 'near' and hit is None:
                    hit = t
            first.append(hit)
        return first, starts[-1]

    def test_warning_before_divergence_is_shared(self):
        (fill, cancel), split = self.run_pair(True)
        self.assertIsNotNone(fill)
        self.assertLess(fill, split)
        self.assertEqual(fill, cancel)

    def test_default_continuous_mode_has_no_prefix_warning(self):
        (fill, cancel), split = self.run_pair(False)
        self.assertIsNone(cancel)


class OfficialOutput(unittest.TestCase):
    def test_version_cycle_flag_and_conditional_column(self):
        import prova
        with tempfile.TemporaryDirectory() as d:
            files = sorted((ROOT/'test-seti'/'yapay').glob('durgun.npz'))
            prova.score(files, Path(d), 'cpu', 'yapay')
            env = json.loads((Path(d)/'ortam.json').read_text(encoding='utf-8'))
            header = (Path(d)/'olcum.csv').read_text(encoding='utf-8').splitlines()[0].split(',')
        self.assertEqual(env['surum'], 'AQUA-V5.9')
        self.assertEqual(env['dongu_tahmini'], os.getenv('AQUA_DONGU', '0')=='1')
        self.assertIn('kosullu', header)


class TelemetryLatch(unittest.TestCase):
    def test_latch_visible_while_unseen(self):
        tr = Tracker(12)
        out = io.StringIO()
        feed = Feed(out)
        for i, x in enumerate((12.3, 12.3, 12.3, None, None)):
            r = tr.update(i/5, x)
            feed.write(1, 'camera', 12, r, tr.conditional, tr.latch)
        last = json.loads(out.getvalue().splitlines()[-1])
        self.assertEqual(last['state'], 'unseen')
        self.assertTrue(last['latched'])


class Invariants(unittest.TestCase):
    def test_default_and_flags(self):
        from unittest.mock import patch
        from ayarlar import cycles_enabled
        self.assertFalse(Tracker(12).forecast_cycles)
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(cycles_enabled())
            os.environ['AQUA_DONGU'] = '1'
            self.assertTrue(cycles_enabled())
            os.environ['AQUA_DONGU'] = 'maybe'
            with self.assertRaises(ValueError):
                cycles_enabled()

    def test_decode_matches_label_coordinates(self):
        from algila import locate
        for y in (24.5, 76.5, 162.5):
            z = -((np.arange(192)[:, None] - (y+.5))**2) + np.ones((1,10))*4
            self.assertAlmostEqual(locate(z)[0], y)

    def test_logits_detect_difference_without_peak_change(self):
        from kart_logit_kiyas import summary
        a = np.zeros((3, 192, 10))
        a[:, 80, :] = 6
        result = summary(a, a+.125, np.full(3, 16.))
        self.assertEqual(result['ayni_tepe_orani'], 1.)
        self.assertEqual(result['fark_maks'], .125)

    def test_cpu_twice_rejected(self):
        from kart_logit_kiyas import read
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'cpu.npz'
            np.savez(p, meta=json.dumps({'motor':'cpu'}), keys=[], spans=[], logits=[])
            with self.assertRaises(ValueError):
                read(p, 'tidl8')


if __name__ == '__main__':
    unittest.main()
