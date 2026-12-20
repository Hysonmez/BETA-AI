"""Verify pairing, contribution direction, thresholds and locked replay integration."""
import csv
import json
import unittest
import numpy as np

from training import ablate19 as ab

I = ab.IDX


def paired():
    a = np.zeros((6,len(ab.new.COLS)))
    a[:,I['ix']] = 19+50*np.arange(6)
    a[:,I['slot']] = 3
    a[:,I['yes']] = [1,0,0,1,1,1]
    a[:,I['selected']] = [1.5,1.,1.50001,2.,1.5,1.3]
    a[:,I['delay']] = [.9000001,.2,.3,.3,.901,.3]
    a[:,I['mix']] = a[:,I['selected']]+.25
    a[:,I['mu']] = a[:,I['selected']]+.125
    b = a.copy()
    b[:,I['yes']] = [0,1,1,0,0,1]
    return a,b


class PairedDifferences(unittest.TestCase):
    def test_direction_and_inclusive_bounds(self):
        a,b = paired()
        row = ab.compare(a,b,'static')
        self.assertEqual(row['changed'],5)
        for name in ('wrong_added','wrong_avoided','true_added','true_lost','late_added'):
            self.assertEqual(row[name],1,name)
        self.assertEqual(row['late_avoided'],0)
        self.assertEqual(row['correct'],2)
        self.assertEqual(row['wrong'],1)
        self.assertEqual(row['late'],0)

    def test_no_counterfactual_mixture_for_old_version(self):
        a,b = paired()
        a[:,I['base_yes']] = b[:,I['yes']]
        a[:,I['base_mu']] = b[:,I['mu']]
        row = ab.compare(a,b[:,:len(ab.old.COLS)],'v18')
        self.assertIsNone(row['mix_mae'])
        self.assertIsNone(row['mix_changed'])
        a[0,I['base_yes']] = 1
        with self.assertRaisesRegex(ValueError,'offer'):
            ab.compare(a,b,'v18')

    def test_estimate_changes_do_not_imply_changed_offers(self):
        a,_ = paired()
        b = a.copy()
        b[:,I['mix']] += .5
        row = ab.compare(a,b,'no_physics')
        self.assertEqual(row['mix_changed'],len(a))
        self.assertAlmostEqual(row['mae'],.125)
        self.assertAlmostEqual(row['mix_mae'],.75)
        self.assertAlmostEqual(row['mix_mae_reduction'],.5)
        self.assertEqual(row['changed'],0)

    def test_mismatch_and_bad_flags_are_not_counted(self):
        a,b = paired()
        for feature in ('ix','slot','first','selected','delay','model','wave','hf','mix'):
            with self.subTest(feature=feature),self.assertRaises(ValueError):
                bad = b.copy()
                bad[0,I[feature]] += .1
                ab.compare(a,bad,'static')
        with self.assertRaises(ValueError):
            ab.compare(a,b[::-1],'static')
        b[0,I['yes']] = .5
        with self.assertRaisesRegex(ValueError,'invalid decision'):
            ab.compare(a,b,'static')


class ReplaySmoke(unittest.TestCase):
    def test_one_raw_stream_all_modes(self):
        # Load an intact archive key before narrowing to a chronological prefix.
        original = next(ab.new.cases('prior'))
        key = original[0]
        ix,g,y,t = (a[:3] for a in original[1:])
        raw = tuple(d[:3] for d in ab.new.clips('prior',*original))
        full = ab.new.series(ab.new.Team(),key,ix,g,y,t,raw)
        previous = ab.old.series(ab.old.Team(),key,ix,g,y,t)['v18']
        for mode in ab.MODES:
            with self.subTest(mode=mode):
                other = previous if mode=='v18' else ab.new.series(
                    ab.new.Team(mode),key,ix,g,y,t,None if mode=='blocks' else raw)
                self.assertEqual(ab.compare(full,other,mode)['n'],3)

    def test_report_reconciles_with_sources(self):
        folder = ab.new.DOC/'ablation'
        info = json.loads((folder/'audit.json').read_text())
        self.assertEqual(info['requests'],12496)
        self.assertEqual(info['keys'],37)
        with (folder/'paired.csv').open(newline='') as f:
            data = list(csv.DictReader(f))
        lookup = {(r['mode'],r['group']):r for r in data}
        self.assertEqual(len(lookup),len(data))
        for mode in ab.MODES:
            all_rows = lookup[mode,'all']
            for name in ('n','yes','correct','wrong','late','changed',
                         'true_added','true_lost','wrong_avoided','wrong_added'):
                total = int(all_rows[name])
                self.assertEqual(total,sum(int(lookup[mode,g][name]) for g in ab.new.ALL))
                self.assertEqual(total,sum(int(lookup[mode,g][name]) for g in ('raw','coarse')))
            self.assertEqual(int(all_rows['correct'])+int(all_rows['true_added'])-
                             int(all_rows['true_lost']),int(lookup['full','all']['correct']))
            self.assertEqual(int(all_rows['wrong'])-int(all_rows['wrong_avoided'])+
                             int(all_rows['wrong_added']),int(lookup['full','all']['wrong']))


if __name__=='__main__':
    unittest.main()
