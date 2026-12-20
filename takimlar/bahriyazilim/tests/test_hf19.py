"""No hardware, external data or training imports."""
import json
import unittest

import numpy as np
from src.hf19 import DOC, Predictor, encode, accept
from training.replay_hf19 import verify, gates, summarize, predict
from training.confirm17 import load, DATA


class HighRate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Predictor()

    def test_shape_and_ranges(self):
        for g in (np.zeros((79,3)),np.zeros((81,3)),np.zeros((80,6)),
                  np.full((80,3),np.nan),np.full((80,3),np.inf),np.full((80,3),2001)):
            with self.assertRaises(ValueError):
                self.p.infer(g)

    def test_angular_slope(self):
        h=np.zeros((1,80,3))
        h[0,:,0]=np.arange(80)*.01
        z,s=encode(h)
        self.assertEqual(z.shape,(1,157))
        # A constant 1 degree/s^2 gives 0.03 degree/s between the centres.
        np.testing.assert_allclose(z[0,48:96:3]*s/2.,.03,atol=1.e-6)
        np.testing.assert_allclose(z[0,-17:-1],0,atol=1.e-6)

    def test_threshold_boundaries(self):
        self.assertEqual(self.p.cutoff,.98)
        self.assertTrue(accept(1.5,2.,.98,.98))
        self.assertFalse(accept(1.500001,2.,1.,.98))
        self.assertFalse(accept(1.,1.,.9799,.98))
        self.assertTrue(accept(1.,1.5,.90,None))
        self.assertFalse(accept(1.,1.50001,.90,None))

    def test_history_only(self):
        h=np.random.default_rng(19).normal(size=(1,168,6)).astype('f')
        z=predict(self.p,h,False)[0]
        h[:,80:,:]=17.
        h[:,:80,3:]=-40.
        after=predict(self.p,h,False)[0]
        np.testing.assert_array_equal(z[0,0],after[0,0])
        self.assertFalse(np.array_equal(z[0,-1],after[0,-1]))

    def test_first_positive_is_final(self):
        flags=np.ones((1,9),bool)
        y=np.zeros((1,10))
        y[0,0]=3.
        r=summarize(np.ones((1,9,3)),flags,y,y*0,np.ones((1,9))*110.)
        self.assertEqual((r['yes'],r['wrong'],r['correct']),(1,1,0))

    def test_all_replays(self):
        summary=json.loads((DOC/'replay/metrics.json').read_text())
        self.assertEqual(verify(),summary['lock'])
        manifest=json.loads((DATA/'manifest.json').read_text())
        totals={}
        with np.load(DOC/'replay/trace.npz',allow_pickle=False) as f:
            for item in manifest:
                x,ns,start,y,dt,ix=load(item)
                z,_=predict(self.p,x,False)
                np.testing.assert_allclose(z,f[item['key']],rtol=1.e-4,atol=3.e-5)
                lead=(start[:,:9]-ns[:,79:160:10])*1.e-6
                self.assertGreater(lead.min(),20)
                for method,eligible in gates(z,self.p.cutoff).items():
                    r=summarize(z,eligible,y,dt,lead)
                    name=item['group']+'.'+method
                    stats=totals.setdefault(name,dict.fromkeys(('n','yes','correct','wrong','late'),0))
                    for k in stats:
                        stats[k]+=r[k]
        for key,items in totals.items():
            for metric,count in items.items():
                self.assertEqual(count,summary['summary'][key][metric],(key,metric))


    def test_integrated_shifts(self):
        meta=json.loads((DOC/'integrated/summary.json').read_text())
        with np.load(DOC/'integrated/numeric.npz',allow_pickle=False) as z:
            self.assertEqual(len(z.files),250)
            raw=np.concatenate([z[k] for k in z.files])
            fields={name:raw[:,i] for i,name in enumerate(meta['columns'])}
            yes=fields['yes']>0
            bad=fields['selected']>1.5
            late=fields['delay']>.9000001
            self.assertEqual(len(raw),meta['all']['n'])
            self.assertEqual(int((yes&~bad&~late).sum()),meta['all']['correct'])
            self.assertEqual(int((yes&bad).sum()),meta['all']['wrong'])
            self.assertEqual(int((yes&late).sum()),meta['all']['late'])
            self.assertEqual(int(fields['earlier'].sum()),0)
            self.assertTrue(np.all(fields['lead_ms'][yes]>20))
            for target in meta['unique']:
                for phase in target['phases']:
                    rows=z["DMIAN-%02d.%02d"%(target['voyage'],phase)]
                    hit=rows[rows[:,2]==1]
                    self.assertTrue(np.any(hit[:,0]+hit[:,1]+2==target['block']))


if __name__=='__main__':
    unittest.main()
