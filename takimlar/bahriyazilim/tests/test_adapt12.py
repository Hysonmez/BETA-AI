import unittest
from unittest.mock import Mock
import numpy as np
from src.adapt12 import Adaptive, VesselFit, confirm, summarize, LIMIT
from src.predict09 import Candidate
from src.live12 import monitor
from training.eval12 import inputs, run, summary


class AdaptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=Candidate()
        cls.t,cls.h=inputs(2)

    def test_same_cut(self):
        rows=[]
        for i in range(1,6):
            rows.extend(run(self.model,i)[0])
        s=summary(rows)
        self.assertEqual((s['n'],s['feasible'],s['primary'],s['tentative'],s['cancelled'],s['extra'],s['extra_wrong']),(173,21,0,4,1,3,0))
        self.assertEqual(s['missed'],18)
        self.assertEqual(s['late_targets'],0)

    def test_ridge_uses_only_matured_pairs(self):
        a=VesselFit()
        for r in self.h[:400]:a.observe(r)
        # Last row 399. Predictors ending at 198..397 may only learn 200..399.
        q=self.h[:400,:15].astype(float).reshape(400,5,3)
        x=np.concatenate([q[197:397],q[198:398]],axis=1).transpose(0,2,1).reshape(-1,10)
        y=q[200:400].transpose(0,2,1).reshape(-1,5)
        np.testing.assert_allclose(a.A,x.T@x+10*np.eye(10),atol=1e-7)
        np.testing.assert_allclose(a.B,x.T@y,atol=1e-7)
        self.assertEqual(len(a.xy),200)

    def test_signal_cannot_read_future(self):
        def prefix(h):
            engine=Adaptive(self.model)
            return [engine.push(t,x) for t,x in zip(self.t[:429],h)]
        original=prefix(self.h)
        changed=self.h.copy()
        changed[428:]=summarize(np.full((10,3),15.))
        alternate=prefix(changed)
        self.assertEqual(original[:428],alternate[:428])
        self.assertEqual(original[426]['status'],'provisional')
        self.assertEqual(original[427]['status'],'confirmed')
        self.assertEqual(original[427]['target'],428)
        self.assertLess(original[428]['rms'],LIMIT)
        self.assertGreater(alternate[428]['rms'],LIMIT)

    def test_gap_invalidates_proposal(self):
        engine=Adaptive(self.model)
        for t,h in zip(self.t[:427],self.h):out=engine.push(t,h)
        self.assertEqual(out['status'],'provisional')
        self.assertEqual(engine.push(self.t[428],self.h[428])['status'],'reset')
        self.assertIsNone(engine.pending)
        self.assertEqual(len(engine.fit.xy),0)
        self.assertEqual(engine.push(self.t[429],self.h[429])['status'],'tracking')

    def test_calibration_not_shared_between_vessels(self):
        a=Adaptive(self.model)
        for t,h in zip(self.t[:250],self.h):a.push(t,h)
        a.reset()
        b=Adaptive(self.model)
        for t,h in zip(self.t[:450],self.h):
            self.assertEqual(a.push(t,h),b.push(t,h))

    def test_immutable_inputs_and_invalid_signals(self):
        m=Adaptive(self.model)
        for a in [np.zeros(22),np.zeros((23,1)),np.full(23,float('nan')),np.full(23,-4.),np.r_[np.ones(21),0.,0.]]:
            self.assertEqual(m.push(.1,a)['status'],'reset')
        self.assertEqual(m.push(float('nan'),self.h[0])['status'],'reset')
        self.assertEqual(m.push(.1,self.h[0])['status'],'tracking')
        self.assertEqual(m.push(.1,self.h[0])['status'],'reset')

    def test_angular_acceleration_veto(self):
        x=np.zeros((10,3))
        x[:5,0]=-.6
        x[5:,0]=.6
        self.assertFalse(confirm(.6,.6,summarize(x))[0])
        self.assertTrue(confirm(.6,.6,summarize(abs(x)))[0])

    def test_model_failure_withholds_extras(self):
        model=Mock(cfg=self.model.cfg)
        model.scores.side_effect=RuntimeError('fault')
        a=Adaptive(model)
        ev=[a.push(t,x) for t,x in zip(self.t[:80],self.h)]
        self.assertTrue(any(r['status']=='reset' for r in ev))
        self.assertFalse(any(r['status'] in ('confirmed','provisional') for r in ev))

    def test_live_start_and_gap(self):
        def samples():
            for i in range(550):
                yield i*.01, np.array([0.,0.,-9.81,np.sin(i)*.05,0.,0.])
            yield 6., np.array([0.,0.,-9.81,0.,0.,0.])
        log=list(monitor(samples(),self.model))
        self.assertEqual(log[0]['status'],'calibrated')
        self.assertEqual(log[-1]['status'],'reset')
        self.assertTrue(any('primary' in e for e in log))
        self.assertFalse(any(e['status']=='confirmed' for e in log))

    def test_shift_invariant_rotation(self):
        rng=np.random.default_rng(111)
        block=rng.normal(size=(120,10,3))
        a=summarize(block);b=summarize(block[:,:,[1,2,0]])
        x,y=VesselFit(),VesselFit()
        for p,q in zip(a,b):
            x.observe(p);y.observe(q)
        np.testing.assert_allclose(x.A,y.A,atol=1.e-6)
        np.testing.assert_allclose(x.B,y.B,atol=1.e-6)

if __name__=='__main__':unittest.main()
