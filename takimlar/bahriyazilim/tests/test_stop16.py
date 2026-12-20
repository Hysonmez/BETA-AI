"""Contract tests for the frozen candidate and the separate passive recorder."""
import unittest
from dataclasses import replace
import numpy as np
from src.input16 import encode
from src.stop16 import Network,Planner,Settings,Vessel,advantage
from src.observed16 import Recorder
from src.demo16 import Recorded
from src.fast16 import fast_input,decode,decide
from training.live16 import events
from training.quota16 import ranked
from training.choose16 import fitting

class Policy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=Settings.load()
        cls.model=Network(cls.cfg.seed)
        cls.x=next(fitting('dev'))[2][:4].copy()

    def planner(self):
        return Planner(self.cfg,self.model)

    def test_frozen(self):
        self.assertEqual((self.cfg.seed,self.cfg.mode,self.cfg.cap),(1602,'blend',8))
        for change in [dict(seed=5),dict(mode='other'),dict(cap=10),dict(q=np.nan),dict(wait_bias=np.inf)]:
            with self.assertRaises(ValueError):replace(self.cfg,**change)

    def test_new_input_only_after_completion(self):
        # Simulate one request twice with an unrelated future tail.
        g=self.x[0].copy()
        other=g.copy()
        other[20:]*=-22
        a,b=self.planner(),self.planner()
        for k in range(20):
            ra=a.push(k/10,g[k],1.75)
            rb=b.push(k/10,other[k],1.75)
            self.assertEqual(ra,rb)
        self.assertEqual(len(a.cal.res),0)

    def test_early_exit_invariant(self):
        x=self.x[0].copy()
        planner=self.planner()
        for i in range(9):
            row=planner.evaluate(x[i:i+20],i)
            if row['state']=='selected':break
        x[i+20:]=np.nan
        p=self.planner()
        for k in range(i+1):again=p.evaluate(x[k:k+20],k)
        self.assertEqual(again,row)
        self.assertEqual(row['state'],'selected')

    def test_rotation(self):
        x=self.x[:,:20].copy()
        y=x[:,:,[1,2,0]].copy()
        y[:,:,:2]*=-1
        np.testing.assert_allclose(encode(x)[0],encode(y)[0],rtol=1e-4,atol=1e-5)
        np.testing.assert_allclose(self.model.infer(x),self.model.infer(y),rtol=1e-4,atol=2.e-5)

    def test_rotation_fast(self):
        a=np.random.default_rng(83).normal(size=(8,100,3)).astype('f')
        for b in (True,False):
            x,s=fast_input(a,b)
            y,t=fast_input(a[:,:,[1,2,0]],b)
            np.testing.assert_allclose(x,y,rtol=1e-4,atol=1e-5)
            np.testing.assert_allclose(s,t,rtol=1e-5)

    def test_bad_stream_resets(self):
        p=self.planner()
        for i in range(19):p.push(i*.1,[1,2,3],1.)
        self.assertEqual(p.push(2.6,[1,2,3],1.)['state'],'reset')
        self.assertFalse(p.history)
        self.assertEqual(p.push(3.,[0,0,np.inf],1.)['state'],'reset')
        self.assertEqual(p.push(3.,[0,0,0],-1.)['state'],'reset')
        self.assertEqual(p.push(4.,[0,0,0],1.,request=True)['state'],'warming')

    def test_time_budget_and_no_out_of_range(self):
        z=np.ones(31)
        z[21:]=1e3
        for j in range(8):self.assertEqual(self.planner().decide(z,j)['state'],'wait')
        self.assertEqual(self.planner().decide(z,8)['state'],'selected')
        with self.assertRaises(ValueError):self.planner().decide(z,9)
        for n in (-1,10):
            with self.assertRaises(ValueError):advantage(z[None],n,'blend')

    def test_missing_or_invalid_model_withholds(self):
        for x in [np.zeros((0,3)),np.ones((19,3)),np.full((20,3),np.inf),np.full((20,3),1001.)]:
            r=self.planner().evaluate(x,0)
            self.assertTrue(r['fallback'])
            self.assertEqual(r['decision'],'temkinli')
        with self.assertRaises(ValueError):Network(0)

    def test_margin_uses_matching_feedback_once(self):
        v=Vessel(self.cfg)
        z=np.zeros(31)
        z[0]=1
        old=v.inspect(z)
        v.commit(1.,.14)
        for mu,y in [(1.01,1.),(1.,-1.),(1.,np.nan)]:
            with self.assertRaises(ValueError):v.observe(mu,y)
        with self.assertRaises(RuntimeError):v.commit(1.,.14)
        self.assertEqual(v.inspect(z),old)
        v.observe(1.,.9)
        with self.assertRaises(ValueError):v.observe(1.,.9)
        for i in range(8):
            v.commit(1.,.14)
            v.observe(1.,2.)
        self.assertEqual(v.inspect(z),old)
        v.commit(1.,.14)
        v.observe(1.,2.)
        self.assertGreater(v.inspect(z)[0],old[0])
        for i in range(64):
            v.commit(1.,.14)
            v.observe(1.,1.)
        self.assertEqual(len(v.res),40)
        self.assertLess(v.inspect(z)[0],old[0])

    def test_first_acceptable_only(self):
        z=np.zeros((3,9,3))
        z[:,[3,6],2]=.90
        z[0,3,1]=1.5
        z[1,3,1]=1.6
        z[2,:,2]=.1
        np.testing.assert_array_equal(decide(z),[3,6,-1])
        np.testing.assert_array_equal(ranked(z)[0],[1,0])
        with self.assertRaises(ValueError):decode(np.zeros((1,2)),np.ones((1,1)))

    def test_real_trace_event_order(self):
        a=Recorded(True)
        with self.assertRaises(ValueError):a.step(1)
        pending={}
        seen=0
        for i in range(750):
            r=a.step(i)
            if i%50<21:self.assertNotIn('rms',r)
            for key,v in r['actions'].items():
                self.assertEqual(i%50,v['slot']+19)
                self.assertNotIn('actual',v)
                self.assertNotIn('first',v)
                self.assertNotIn(key,pending)
                pending[key]=i
            for key,v in r['feedback'].items():
                self.assertEqual(i,pending.pop(key)+2)
                self.assertEqual(v['actual'],r['rms'])
                seen+=1
        self.assertFalse(pending)
        self.assertEqual(seen,30)

    def test_passive_is_not_advance_consent(self):
        r=Recorder()
        r.commit(20,8,False)
        with self.assertRaises(RuntimeError):r.commit(25,2,True)
        with self.assertRaises(ValueError):r.close(29,.1,.80)
        event=r.close(30,1.5,.9)
        self.assertTrue(event.recorded)
        self.assertFalse(event.lead_approval)
        with self.assertRaises(RuntimeError):r.close(30,1.51,.9)
        with self.assertRaises(ValueError):r.commit(20,0,False)

    def test_passive_fails_closed(self):
        for rms,t,i,status in [(1.51,.9,31,'motion'),(1.,.900001,31,'late'),(np.nan,.1,31,'invalid'),
                                (.1,-1,31,'invalid'),(.1,0.,32,'missed')]:
            r=Recorder()
            r.commit(20,9,True)
            e=r.close(i,rms,t)
            self.assertTrue(e.lead_approval)
            self.assertFalse(e.recorded)
            self.assertEqual(status,e.reason)

    def test_live_reset_on_invalid_input(self):
        p=self.planner()
        r=list(events([(0.,[1,2],.1,0,0)],{'stop':p}))
        self.assertEqual(r[0]['status'],'reset')
        self.assertEqual(p.counter,0)

if __name__=='__main__':unittest.main()
