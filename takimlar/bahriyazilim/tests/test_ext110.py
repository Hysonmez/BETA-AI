"""Offline checks. The archived gyro is never assigned invented timestamps."""
import csv
import json
import unittest
import numpy as np

from training import ablate_ext110 as diag


class ClockRules(unittest.TestCase):
    def test_linear_interpolation_uses_only_closed_samples(self):
        x = np.arange(65,dtype='f')[None,:,None]*np.ones((2,1,3),dtype='f')
        baseline = diag.interpolate(x)
        self.assertEqual(baseline.shape,(2,160,3))
        for slot in range(9):
            first = 10*slot
            end = 32+4*slot  # original 40 Hz index 79+4*slot relative to 47
            h = baseline[:,first:first+80]
            self.assertAlmostEqual(h[0,0,0],.4+4*slot,places=5)
            np.testing.assert_array_equal(h[:,-1],x[:,end])
            changed = x.copy()
            changed[:,end+1:] += 500
            np.testing.assert_array_equal(h,diag.interpolate(changed)[:,first:first+80])
            self.assertEqual(84+4*slot-(47+end),5)

    def test_wrong_dimensions_and_nonfinite_raw_are_rejected(self):
        for data in [np.zeros((64,3)),np.zeros((1,66,3)),np.full((1,65,3),np.nan)]:
            with self.assertRaises(ValueError):
                diag.interpolate(data)

    def test_matching_real_means_labels_and_ids(self):
        _,ix,g,y,_ = next(diag.archive.datasets())
        x = diag.load40(ix,g,y)
        self.assertEqual(x.shape,(1910,65,3))
        self.assertEqual(x.dtype,np.float32)
        with self.assertRaises(ValueError):
            diag.load40(ix[::-1],g,y)
        bad = y.copy()
        bad[0,0] += .05
        with self.assertRaises(AssertionError):
            diag.load40(ix,g,bad)


class BlockControl(unittest.TestCase):
    def test_counterfactual_at_the_selected_instant(self):
        key,ix,g,y,t = next(diag.archive.datasets())
        inputs = [key,*[a[:11] for a in (ix,g,y,t)]]
        p = diag.Probe()
        old = diag.previous.series(p,*inputs)
        alternate = diag.previous.series(diag.Team('no_risk'),*inputs)
        diag.aligned(old,alternate)
        a = np.array(p.records)
        np.testing.assert_array_equal(a[:,1],old[:,diag.ID['yes']])
        np.testing.assert_array_equal(a[:,1+diag.FIELDS.index('no_risk')],
                                      alternate[:,diag.ID['yes']])
        np.testing.assert_allclose(a[:,-2],alternate[:,diag.ID['upper']],rtol=0,atol=1e-10)
        self.assertEqual(len(p.other.res),11)
        p.reset()
        self.assertEqual(len(p.other.res),0)

    def test_no_risk_rows_match_frozen_v19_replays(self):
        def rows(path):
            with path.open(newline='') as stream:
                return list(csv.DictReader(stream))
        current = rows(diag.DOC/'paired.csv')
        old = rows(diag.ROOT/'docs/v19/ablation/paired.csv')
        expected = {(r['group'],r['mode']):r for r in old}
        counts = {}
        for row in current:
            if row['method'] not in ('full','no_risk'):
                continue
            item = expected[row['group'],row['method']]
            for field in ('n','correct','wrong','late','changed'):
                self.assertEqual(row[field],item[field])
            if row['method']=='no_risk':
                counts[row['group']] = int(row['changed'])
        self.assertEqual(set(counts),set(diag.GROUPS))
        self.assertEqual(sum(counts.values()),21)
        changes = rows(diag.DOC/'changes.csv')
        self.assertEqual(len(changes),sum(counts.values()))
        for c in changes:
            self.assertEqual((c['old'],c['new']),('0','1'))
            self.assertLessEqual(float(c['actual']),1.5)
            self.assertLessEqual(float(c['delay_s']),.9000001)
            upper = float(c['estimate'])+float(c['q'])*float(c['wave_tail'])
            self.assertAlmostEqual(upper,float(c['new_upper']),places=10)
            self.assertLessEqual(upper,1.5)
        diagnosis = json.loads((diag.DOC/'diagnosis.json').read_text())
        for group,n in counts.items():
            self.assertEqual(sum(diagnosis['additional_offers_previously_blocked'][group].values()),n)


if __name__=='__main__':
    unittest.main()
