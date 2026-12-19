import unittest,json
from src.evaluate09 import *
from src.features09 import features
from src.predict09 import harmonic, Forecast
from src.budget09 import classify,rate_limit
from src.student09 import Student

class V09(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=Candidate()
        cls.data=segment(ROOT/'test-seti',UNSEEN[0])
        cls.g=cls.data[2][0]

    def test_locked(self):
        import hashlib
        for line in (ROOT/'docs/plan09.sha256').read_text().splitlines():
            digest,name=line.split('  ')
            if not name.startswith('training/'):
                artifact=ROOT/'docs/frozen09'/name if name=='src/live09.py' else ROOT/name
                self.assertEqual(hashlib.sha256(artifact.read_bytes()).hexdigest(),digest)

    def test_coverage(self):
        self.assertEqual(sum(len(segment(ROOT/'test-seti',k)[0]) for k in UNSEEN),1600)
        self.assertEqual(sum(COUNTS.values()),1686)

    def test_invariant(self):
        a=self.g[:20]
        b=a[:,[2,0,1]]*np.array([-1,1,1])
        np.testing.assert_allclose(self.m.scores(a)[0],self.m.scores(b)[0],atol=2e-5)
        np.testing.assert_allclose(harmonic(a[None])[0],harmonic(b[None])[0],atol=2e-5)

    def test_sequence_batch(self):
        g=self.data[2][:12,:20]
        batch=Forecast(['tcn','gru'])
        results=batch(g)[0]
        for k,p in results.items():
            np.testing.assert_allclose(p,np.stack([batch(v[None])[0][k][0] for v in g]),atol=2e-5)

    def test_valid(self):
        for v in [np.full((20,3),np.nan),self.g[:19],self.g[:21]]:
            with self.assertRaises(ValueError):features(v)
        with self.assertRaises(ValueError):self.m.choose(self.g[:20],10)

    def test_timeouts_and_prefix(self):
        for name,p in PROFILES.items():
            app=Planner(self.m,name)
            for g in self.data[2][:12]:
                a=choose(app,g)
                self.assertLessEqual(a['slot'],p.cap)
                self.assertEqual(a,choose(app,g[:20+a['slot']]))
                if name=='urgent':self.assertEqual(a['slot'],0)

    def test_full_stream(self):
        for name,p in PROFILES.items():
            app=Planner(self.m,name)
            r=choose(app,self.g)
            for i in range(40):
                a=app.push(i/10,self.g[min(i,28)],.3)
                if i==19+r['slot']:self.assertEqual(r,a)
                self.assertEqual(len(app.cal.res),int(i>=19+r['slot']+1+p.blocks))

    def test_target_isolation(self):
        def subset():return [a[:12].copy() for a in self.data]
        d=subset()
        a=measure(self.m,'test',d)
        d[3][-1]+=99
        b=measure(self.m,'test',d)
        for k in ['slot','estimate','upper','decision']:self.assertEqual(a[-1][k],b[-1][k])

    def test_gap(self):
        p=Planner(self.m)
        for i in range(40):p.push(i/10,[0,0,0],0)
        self.assertEqual(len(p.cal.res),1)
        self.assertEqual(p.push(6,[0,0,0],0)['state'],'reset')
        self.assertFalse(p.cal.res)
        self.assertEqual(p.push(6.1,[0,0,0],0,True)['state'],'warming')

    def test_failure(self):
        class Broken:
            cfg=Candidate().cfg
            def scores(self,g):raise RuntimeError('fault')
        p=Planner(Broken())
        for i in range(30):
            v=p.push(i/10,[0,0,1],1)
            if v['state']=='selected':break
        self.assertTrue(v['fallback'])
        self.assertEqual(v['decision'],'temkinli')
        self.assertIsNone(p.pending)
        with self.assertRaises(RuntimeError):choose(p,self.g)

    def test_declined_tidl(self):
        with self.assertRaises(ValueError):Student('bogus')

    def test_budget(self):
        self.assertAlmostEqual(rate_limit(.15,1),1.5)
        self.assertEqual(rate_limit(.5,5),1)
        with self.assertRaises(ValueError):rate_limit(float('nan'),1)
        r=choose(Planner(self.m),self.g)
        self.assertEqual(classify(r,.15,1),'within' if r['decision']=='oner' else 'withhold')
        self.assertEqual(classify(dict(r,fallback=True),10,1),'withhold')

    def test_dmian(self):
        n=0
        for i in range(1,6):
            with np.load(ROOT/f'data/dm09-{i}.npz',allow_pickle=False) as d:
                self.assertTrue(np.all(np.diff(d['ix'])>=50))
                self.assertEqual(d['g'].shape,(len(d['ix']),29,3))
                n+=len(d['ix'])
        self.assertEqual(n,173)
