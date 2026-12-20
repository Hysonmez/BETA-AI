"""Check CPU packaging and real delivery contracts, including deadline failure."""
import unittest
import numpy as np
from src.fast19 import FastTeam,FastDelivery,Clock
from src.ensemble18 import experts
from training.rapid19 import check_bundle
from training.replay19 import Team,series,clips,cases
from training.flow19 import continuous

class FastTests(unittest.TestCase):
    def test_reference(self):
        check_bundle()
        original=Team()
        optimized=FastTeam()
        for group in ('prior','legacy','holdout','mito'):
            key,ix,g,y,t=next(iter(cases(group)))
            stream=clips(group,key,ix,g,y,t)
            if stream is not None:stream=tuple(a[:8] for a in stream)
            src=key,ix[:8],g[:8],y[:8],t[:8],stream
            a,b=series(original,*src),series(optimized,*src)
            cols=[0,1,2,5,6,7,8,10,11,20,24,27,28,29,30,35]
            np.testing.assert_array_equal(a[:,cols],b[:,cols])
            np.testing.assert_allclose(a[:,3:5],b[:,3:5],atol=8e-5,rtol=5e-5)

    def test_synthetic(self):
        clock=Clock()
        a,b,c=experts()
        rng=np.random.default_rng(1920)
        for scale in (0.,.01,.5,2.,20.,100.):
            g=rng.normal(size=(20,3))*scale
            clock.begin(g)
            x,y,z,s=clock.current
            np.testing.assert_allclose(x,a.net.infer(g[None]),atol=1e-4,rtol=1e-4)
            np.testing.assert_allclose(y,b.net.infer(g[None]),atol=1e-4,rtol=1e-4)
            np.testing.assert_allclose(z[0],c.model.scores(g)[0],atol=1e-4,rtol=1e-4)
        with self.assertRaises(ValueError):clock.begin(np.full((20,3),np.nan))
        with self.assertRaises(RuntimeError):clock.scores(g)

    def test_freeze(self):
        app=FastDelivery(clock_ns=lambda:3_000_000_000)
        x=np.arange(30).reshape(10,3)*.0001
        for j in range(4):evt=app.push_samples(j,j*100_000_000,x)
        self.assertEqual(evt['reason'],'repeated_block')
        self.assertFalse(app.take(evt))
        self.assertEqual(len(app.sensor),0)

    def test_hf_exception(self):
        app=FastDelivery(clock_ns=lambda:3_000_000_000)
        def fail(x):raise Exception('simulated provider failure')
        app.team.hf.infer=fail
        for j in range(29):
            x=np.arange(j,j+30).reshape(10,3)*.0001
            evt=app.push_samples(j,j*100_000_000,x)
            if evt['state']=='reset':break
        self.assertEqual(evt['state'],'reset')
        self.assertFalse(app.team.active)
        self.assertFalse(app.take(evt))

    def test_true_stream(self):
        app=FastDelivery(clock_ns=lambda:stamp)
        offers=[]
        for key,ix,t,x in continuous():
            app.reset()
            for seq,ns in enumerate(t[9::10]):
                stamp=int(ns)
                r=app.push_samples(seq,stamp,x[seq*10:seq*10+10])
                self.assertNotIn(r['state'],('reset','aborted'))
                if r.get('decision')=='oner':
                    self.assertTrue(app.take(r)); self.assertFalse(app.take(r))
                    offers.append((key,int(r['target_seq'])))
        self.assertEqual(offers,[('DMIAN-03',172)])
