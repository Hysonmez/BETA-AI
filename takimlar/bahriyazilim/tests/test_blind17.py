"""Construction checks for the two frozen external test groups. No predictors."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from training import blind17 as b


class SeafarGridTests(unittest.TestCase):
    def test_unit_conversion_clock_origin_and_next_block(self):
        ticks = np.arange(81, dtype=np.int64)
        rates = np.zeros((len(ticks), 3))
        rates[:, 1] = np.deg2rad(ticks) * 60.
        data, drops = b.seafar_windows(100 * ticks + 87, rates)
        self.assertEqual(drops, 0)
        np.testing.assert_array_equal(data['ix'], [19, 69])
        np.testing.assert_allclose(data['g'][0, :20, 1], ticks[:20])
        np.testing.assert_allclose(data['y'][1, 21:], ticks[71:])
        np.testing.assert_allclose(data['t'][0], np.arange(31)/10.)

    def test_gap_or_duplicate_is_never_imputed_or_used_to_shift_later_requests(self):
        ms = np.arange(131, dtype=np.int64) * 100
        for changed in (np.delete(ms, 30), np.insert(ms, 0, 0),
                        np.insert(ms, 30, 3000), np.delete(ms, 19)):
            data, skipped = b.seafar_windows(changed, np.ones((len(changed), 3)))
            self.assertEqual(skipped, 1)
            np.testing.assert_array_equal(data['ix'], [69,119])

    def test_future_does_not_reach_its_input(self):
        ms = np.arange(31, dtype=np.int64) * 100
        rates = np.ones((31, 3))
        initial, _ = b.seafar_windows(ms, rates)
        for j in range(10):
            alternate = rates.copy()
            alternate[20+j:] *= 100
            other, _ = b.seafar_windows(ms, alternate)
            np.testing.assert_array_equal(initial['g'][0,j:j+20], other['g'][0,j:j+20])
            self.assertGreater(other['y'][0, 21+j], initial['y'][0, 21+j])

    def test_invalid_sources_fail(self):
        ms = 100 * np.arange(31, dtype=np.int64)
        rates = np.ones((31, 3))
        for changed in (ms[::-1], ms + np.arange(len(ms)), np.zeros_like(ms)):
            with self.assertRaises(ValueError):
                b.seafar_windows(changed, rates)
        rates[0,0] = np.nan
        with self.assertRaises(ValueError):
            b.seafar_windows(ms, rates)


class BlindReplayTests(unittest.TestCase):
    def test_exact_licences_private_fields_and_shapes(self):
        records = json.loads((b.DATA/'sources.json').read_text())
        self.assertEqual([v['n'] for v in records], [2852,512,49])
        self.assertEqual([v['excluded'] for v in records], [14,0,0])
        self.assertEqual(records[0]['sha256'], b.SEAHASH)
        for key, rec in zip(b.CANOE, records[1:]):
            self.assertEqual(rec['sha256'], b.CANOE[key][1])
            self.assertGreaterEqual(rec['offset'], 162000000)
            self.assertGreater(rec['gap_s'], 140.)
        self.assertEqual(sum(len(a[1]) for a in b.streams('seafar')), 2852)
        self.assertEqual(sum(len(a[1]) for a in b.streams('canoe17')), 561)
        for k, ix, g, y, t in b.streams():
            self.assertTrue(np.all(np.diff(ix) >= 50))
            self.assertEqual(g.shape, (len(ix),29,3))
            self.assertEqual(y.shape, (len(ix),10))
            self.assertEqual(t.shape, y.shape)
            self.assertTrue(np.all(t[:,0] == 0))
            with np.load(b.DATA/(k+'.npz'), allow_pickle=False) as f:
                self.assertEqual(set(f.files), {'ix','t','g','y'})
                norm = np.linalg.norm(f['g'], axis=2)
                self.assertTrue((norm <= f['y'][:,:29]+1.e-5).all())
                if k == 'seafar':
                    np.testing.assert_allclose(norm, f['y'][:,:29], rtol=1e-6)

    def test_corrupt_and_missing_data_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder/'sources.json').write_text('[]')
            with self.assertRaises(ValueError):
                list(b.streams(folder=folder))
            (folder/'sources.json').write_bytes((b.DATA/'sources.json').read_bytes())
            (folder/'seafar.npz').write_bytes(b'invalid')
            with self.assertRaises(ValueError):
                list(b.streams(folder=folder))
        with self.assertRaises(ValueError):
            list(b.streams('unused'))


if __name__ == '__main__':
    unittest.main()
