"""Offline panel format and evidence validation. No hardware, models or data downloads."""
import base64
import unittest

import numpy as np

from training import panel19 as p


class PanelEvidence(unittest.TestCase):
    def setUp(self):
        self.ix = np.array([19,69,119])
        self.y = np.full((3,10),2.)
        self.y[0,1] = p.LIMIT
        self.y[1,9] = p.LIMIT
        self.y[2,1] = np.nextafter(p.LIMIT, np.inf)
        self.t = np.tile(np.arange(10)*.1, (3,1))
        self.new = np.zeros((3,len(p.COLUMNS)))
        self.new[:,0] = self.ix
        self.new[:,1] = 1
        self.new[:,3:5] = [1.,1.2]
        self.new[:,5] = self.y[:,0]
        self.new[:,6] = self.y[:,1]
        self.new[:,7] = self.t[:,1]
        self.new[:,8] = [1,1,0]
        self.new[:,9] = 2
        self.new[:,12:14] = [1.,2.]
        self.new[:,14:20] = [.1,.3,1.,.5,.25,.25]
        self.new[:,24] = [2,0,0]
        self.new[:,25] = 7
        self.new[:,28] = [1,0,0]
        self.old = self.new[:,:20].copy()
        self.old[:,4] = 2.
        self.old[:,15] = 0
        self.old[:,16] = 6
        self.new[0,2] = 1
        self.new[0,20:24] = [1,.96,.8,1.3]
        self.new[0,3:5] = self.new[0,22:24]
        self.new[0,36:38] = [111.,3.]

    def encode(self):
        raw = p.encode(self.ix,self.y,self.t,self.old,self.new)
        return list(p.ROW.iter_unpack(base64.b64decode(raw,validate=True)))

    def test_preserves_exact_boundary_and_wide_only_opportunity(self):
        first,wide,last = self.encode()
        self.assertEqual([first[1],wide[1],last[1]],[2,512,0])
        self.assertEqual(first[2],1023)
        self.assertEqual(last[4],first[4])  # Plot float32 rounds away the difference.
        self.assertEqual(first[13:15],(1,17))  # V1.8 abstained, V1.9 recommended.
        self.assertEqual((first[22]>>3)&31,2)
        self.assertEqual(first[22]&4,4)
        self.assertEqual(first[22]&512,512)
        self.assertEqual(p.timing(self.old,self.new),[6.,7.])

    def test_no_early_raw_route_and_step_budget_preserved(self):
        self.new[0,35] = 1
        self.new[0,36] = 22.
        first = self.encode()[0]
        self.assertEqual(first[13:15],(1,17))
        self.assertEqual(first[22]&4096,4096)
        self.assertEqual(first[22]&8192,8192)
        self.assertEqual(first[27:29],(22.,3.))
        self.old[0,1] = 3
        self.old[0,6:8] = [self.y[0,3],self.t[0,3]]
        with self.assertRaisesRegex(ValueError,'timing'):
            self.encode()

    def test_sparse_uses_only_previous_settled_bounds(self):
        ix = np.arange(13)
        y,t,old,new = [np.repeat(a[1:2],len(ix),axis=0) for a in (self.y,self.t,self.old,self.new)]
        new[:,0] = new[:,27] = old[:,0] = ix
        new[:2,13] = 1.
        new[12,30] = 1
        blob = p.encode(ix,y,t,old,new)
        self.assertEqual(list(p.ROW.iter_unpack(base64.b64decode(blob)))[12][22]&2048,2048)
        new[2,13] = 1.  # Exactly 25% is outside the sparse regime.
        with self.assertRaisesRegex(ValueError,'frequency'):
            p.encode(ix,y,t,old,new)

    def test_mixed_estimate_can_differ_from_raw_when_confirmed(self):
        self.new[0,24] = 6
        self.new[0,3:5] = [.72,1.02]
        self.new[0,31] = .72
        self.assertAlmostEqual(self.encode()[0][18],.72)

    def test_rejects_shifted_or_fabricated_evidence(self):
        for trace,column,value in [(self.old,0,18),(self.old,1,9),(self.old,2,1),(self.new,6,.2),
                                   (self.new,7,.95),(self.new,8,0),(self.new,28,0),
                                   (self.new,24,0),(self.new,24,15),(self.new,20,0),
                                   (self.new,14,np.nan),(self.new,17,.2),(self.new,29,1),
                                   (self.new,36,0),(self.new,37,-1)]:
            with self.subTest(column=column):
                original = trace[0,column]
                trace[0,column] = value
                with self.assertRaises(ValueError):
                    self.encode()
                trace[0,column] = original

    def test_empty_timing_is_unmeasured(self):
        self.old[:,16] = 0
        self.assertIsNone(p.timing(self.old,self.new)[0])

    def test_standalone_size_and_inline_template(self):
        self.assertEqual(p.TEMPLATE.count('/* STABIL_DATA */null'),1)
        self.assertNotIn('http',p.TEMPLATE)
        self.assertNotIn('fetch(',p.TEMPLATE)
        self.assertLess(len(p.TEMPLATE.encode()) + 12496*p.ROW.size*4//3 + 15000, 2_000_000)


if __name__ == '__main__':
    unittest.main()
