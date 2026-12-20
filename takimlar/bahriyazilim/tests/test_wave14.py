import unittest
import numpy as np
from src.model14 import encode,single,Net,decode
from src.policy14 import Policy,Calibration
from src.predict09 import Candidate
from src.doppler14 import Selector
from training.mito14 import body_rate
from training.eval14 import datasets,check,commit,Planner,RESEARCH
from training.live14 import monitor

class Stub:
    def __init__(self,mu=1.,p=.99,q=1.1):
        self.a=np.repeat(np.array([[mu],[p],[q]]),10,axis=1)
    def predict(self,g):
        return self.a.copy()

class Wave(unittest.TestCase):
    def setUp(self):
        self.g=np.random.default_rng(114).normal(size=(20,3)).astype('f')

    def test_layout(self):
        for h in (self.g,np.zeros_like(self.g),self.g*80):
            x,s=encode(h[None])
            f,d=single(h)
            np.testing.assert_array_equal(x,f)
            self.assertEqual(s[0,0],d)
            self.assertEqual(x.shape,(1,16,4,10))

    def test_invariance(self):
        q=np.linalg.qr(self.g[:3])[0]
        np.testing.assert_allclose(single(self.g@q)[0],single(self.g)[0],atol=1e-5)

    def test_invalid(self):
        for bad in (self.g[:-1],self.g*np.nan,self.g*2000):
            with self.assertRaises(ValueError):
                single(bad)
        with self.assertRaises(ValueError):
            decode(np.zeros(30),0)

    def test_output(self):
        mu,p,q=Net().predict(self.g)
        self.assertTrue(np.all((p>=0)&(p<=1)&(q>=mu)&(mu>=0)))
        self.assertEqual(len(p),10)

    def test_no_early_label(self):
        app=Policy(Stub(),mode='adapt')
        for i in range(21):
            app.push(.1*i,self.g[0],1.2)
        self.assertEqual(len(app.cal.res),0)
        app.push(2.1,self.g[0],1.4)
        self.assertEqual(len(app.cal.res),1)
        self.assertAlmostEqual(app.cal.res[0][0],np.log(1.5/1.1))

    def test_abstain(self):
        for model in (Stub(q=1.51),Stub(p=.89),Stub(p=float('nan')),Stub(q=.2)):
            self.assertEqual(Policy(model,mode='adapt').evaluate(self.g,0)['decision'],'temkinli')

    def test_reset(self):
        app=Policy(Stub(),mode='adapt')
        for i in range(21):
            app.push(.1*i,self.g[0],.1)
        self.assertEqual(app.push(2.3,self.g[0],.1)['state'],'reset')
        self.assertIsNone(app.cal.pending)
        self.assertEqual(len(app.cal.res),0)

    def test_deferred(self):
        net=Stub()
        net.a[0,1:]=.1
        app=Policy(net,mode='adapt')
        for i in range(9):
            self.assertEqual(app.step(self.g,i)['decision'],'bekle')
        self.assertEqual(app.step(self.g,9)['state'],'selected')
        with self.assertRaises(RuntimeError):
            app.step(self.g,0)

    def test_update_bounds(self):
        c=Calibration()
        for _ in range(50):
            c.pending=(1.,.1,1.9)
            c.observe(1.,300.)
        self.assertEqual(len(c.res),32)
        self.assertLessEqual(c.adjust[0],np.exp(.27))
        with self.assertRaises(RuntimeError):
            c.observe(1.,1.)

    def test_prefix(self):
        net=Net()
        gru=Candidate()
        h=np.vstack([self.g,self.g[:9]])
        def replay(a):
            apps=dict(gru=Planner(gru),**{k:Policy(net,gru,k) for k in RESEARCH})
            return commit(apps,a,net,gru)[0]['hybrid']
        first=replay(h)
        h[20+first['slot']:]=20.
        self.assertEqual(first,replay(h))

    def test_heading_wrap(self):
        a=np.array([[359.99,0.,0.],[.01,0.,0.]])
        np.testing.assert_allclose(body_rate(a,np.array([.02])),[[0.,0.,1.]],atol=1e-8)

    def test_disjoint(self):
        for name,n in [('prior',173),('seen',182),('fresh',859),('mito',535)]:
            total=0
            for k,ix,g,y,t in datasets(name):
                check(ix,g,y,t)
                total+=len(ix)
            self.assertEqual(n,total)

    def test_select(self):
        app=Selector()
        with self.assertRaises(ValueError):
            app.choose([0,1],np.ones((2,3)),[0,0])
        with self.assertRaises(ValueError):
            app.choose([.1,.0],np.ones((2,3)),[0,0])
        self.assertEqual(app.choose([0],np.ones((1,3)),[1])['select'],0)

    def test_live(self):
        def sample(i):
            return i*.01,[0,0,9.8,i%5*.01,0,0]
        rows=list(monitor(map(sample,range(500)),Policy(Stub(),mode='adapt')))
        self.assertEqual(sum('primary' in v for v in rows),1)
        self.assertEqual(rows[0]['status'],'calibrated')
        self.assertEqual(rows[-1]['index'],29)

class Boundary(unittest.TestCase):
    def test_cpu(self):
        from src.advice14 import diagnose
        self.assertTrue(diagnose('cpu')['passed'])

    def test_stuck(self):
        from src.advice14 import diagnose
        from unittest.mock import patch
        with patch('src.advice14.Net') as mock:
            mock.return_value.infer.return_value=np.zeros(30)
            self.assertFalse(diagnose('tidl16')['passed'])

    def test_shadow(self):
        from src.advice14 import Advice
        a=Advice()
        b=Advice(True)
        random=np.random.default_rng(1414)
        for i in range(250):
            v=random.normal(size=3)
            r=a.push(i/10,v,float(np.linalg.norm(v)))
            s=b.push(i/10,v,float(np.linalg.norm(v)))
            self.assertEqual(r['primary'],s['primary'])

class ArchiveTests(unittest.TestCase):
    def test_thirteen_trips(self):
        from src.bulk14 import extract
        from src.quality11 import features,transform,ROOT
        from training.score11 import read
        with np.load(ROOT/'model/quality11.npz',allow_pickle=False) as z:
            s=z['scale']
        for i in range(1,14):
            rows=[(v,g) for _,_,v,g,_,_ in read(i)]
            expected=np.concatenate([transform(features(v,g),s) for v,g in rows])
            np.testing.assert_array_equal(extract(rows,s),expected)

    def test_windows(self):
        from src.archive14 import Archive
        from training.score11 import read
        from src.quality11 import Scorer
        model=Archive()
        ref=Scorer()
        rows=[(t,v,g) for i in (12,13) for _,t,v,g,_,_ in read(i)]
        from src.quality11 import features
        self.assertEqual(model.choose(rows),[int(ref.scores(features(v,g))[:len(t)].argmin()) for t,v,g in rows])
        self.assertEqual(model.choose([]),[])

    def test_ties(self):
        from src.bulk14 import best
        self.assertEqual(best(np.array([2.,1.,1.,4.]),[3,1]),[1,0])
        for lengths in ([3,0,1],[4.],[7],[]):
            with self.assertRaises(ValueError):
                best(np.ones(4),lengths)
