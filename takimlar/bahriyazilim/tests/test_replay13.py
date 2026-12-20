import unittest
import numpy as np
from src.replay13 import BASE,GRID,Shadow,pick
from training.ranking13 import restrict
from training.nested13 import select,thresholds
from training.doppler13 import baselines,switches
from training.live13 import timed,report
from training.check13 import compare

class Fake:
    cfg={'floor':.04,'slope':.16,'quantile':1.,'margin':0.}
    def scores(self,g):
        return np.array([1.]+[.8]*9),1.

class Counterfactual(unittest.TestCase):
    def drive(self,app):
        app.begin()
        return [app.step(np.zeros((20,3))) for _ in range(10)]
    def test_earliest_and_gru_separate(self):
        s=Shadow(Fake())
        actions=self.drive(s)
        self.assertIn('gru',actions[9])
        self.assertIn('first_safe',actions[0])
        self.assertEqual(sum(map(len,actions)),5)
    def test_closed_only(self):
        s=Shadow(Fake())
        s.begin()
        s.step(np.zeros((20,3)))
        with self.assertRaises(RuntimeError):
            s.close(np.ones(10))
        self.assertFalse(s.history)
        with self.assertRaises(RuntimeError):
            s.begin()
    def test_counterfactual_actuals(self):
        s=Shadow(Fake())
        self.drive(s)
        y=np.ones(10)
        y[0]=1.51
        history=s.close(y)
        self.assertEqual(history[BASE].tolist(),[1,1])
        self.assertAlmostEqual(s.primary.cal.res[-1],0.)
        with self.assertRaises(RuntimeError):
            s.close(y)
    def test_no_lookahead(self):
        a,b=Shadow(Fake()),Shadow(Fake())
        self.assertEqual(self.drive(a),self.drive(b))
        a.close(np.zeros(10))
        b.close(np.full(10,12.))
        self.assertEqual(a.choice,b.choice)
        self.assertFalse(np.array_equal(a.history[0],b.history[0]))
    def test_invalid_history(self):
        s=Shadow(Fake())
        self.drive(s)
        s.close(np.ones(10))
        s.begin()
        with self.assertRaises(ValueError):
            s.step(np.full((20,3),np.nan))
        self.assertFalse(s.history)
        self.assertEqual(s.choice,{})
    def test_invalid_target(self):
        s=Shadow(Fake())
        self.drive(s)
        with self.assertRaises(ValueError):
            s.close(np.full(10,-.01))
        self.assertIsNone(s.slot)
    def test_budget_guard(self):
        a=np.zeros((40,len(GRID),2),int)
        a[:,:,0]=1
        a[:2,:,1]=1
        self.assertEqual(pick(a),BASE)
        a[:,0,1]=0
        a[:,1,1]=0
        self.assertEqual(pick(a),1)
        self.assertEqual(pick(a[:9]),BASE)
    def test_reset(self):
        s=Shadow(Fake())
        self.drive(s)
        s.close(np.ones(10))
        s.reset()
        self.assertFalse(s.history)
        self.assertFalse(s.primary.cal.res)

class Archive(unittest.TestCase):
    def test_mask(self):
        z=restrict(np.ones((3,48)),True)
        self.assertEqual(z.sum(),24)
        self.assertTrue((z.reshape(3,2,24)[:,:,:20]==0).all())
    def test_outlier(self):
        v=np.array([[0,0,0],[1,0,0],[1,0,0]],float)
        self.assertEqual(baselines(v,np.zeros(3))['robust'],1)
    def test_gate(self):
        self.assertEqual(switches(np.array([.2,.1]),0)['gate0.1'],0)
        self.assertEqual(switches(np.array([.2,0.]),0)['gate0.1'],1)
    def test_gate_without_improvement(self):
        self.assertEqual(select(np.zeros((10,5))),'slow')
        self.assertEqual(select(np.full((10,5),-1.)),'slow')
    def test_gate_uses_minimum(self):
        x=np.ones((10,5))
        x[:,0]=100
        x[0,0]=-1
        self.assertEqual(select(x),'gate0.2')
        self.assertEqual(set(thresholds()),set(range(1,12)))
    def test_compare_rejects_missing(self):
        with self.assertRaises(ValueError):
            compare({'a':[2.]},{'a':[]})

class LiveTiming(unittest.TestCase):
    def test_spi_and_buffer_separate(self):
        class Clock:
            t=0
            def time(self):
                return self.t
            def sleep(self,x):
                self.t+=round(1e9*x)
            def olcum(self):
                self.t+=1000000
                return [0,0,9.81,0,0,(self.t//10000000%2)*.01]
        c=Clock()
        # Only observe the emitted timing fields, not the host's CPU clock.
        events=list(timed(c,6,Fake(),c.time,c.sleep))
        out=report(events)
        self.assertEqual(out['blocks']['n'],40)
        self.assertEqual(out['decisions']['n'],1)
        self.assertEqual(out['blocks']['from_last_ms']['p95'],1.)
        self.assertEqual(out['blocks']['from_first_ms']['p95'],91.)
        self.assertEqual(out['verified'],1)
    def test_reset_breaks_pair(self):
        a=dict(status='tracking',index=0,primary=dict(decision='oner'),spi_ms=1.,compute_ms=2.,
               from_last_ms=3.,from_first_ms=93.,from_read_end_ms=2.)
        b=dict(a,index=2,rms=.01)
        del b['primary']
        r=report([a,dict(status='reset'),b])
        self.assertEqual(r['verified'],0)
        self.assertEqual(r['resets'],1)
