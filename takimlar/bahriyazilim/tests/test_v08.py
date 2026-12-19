import unittest,json,math
from src.final08 import *
from src.policy08 import inputs,Model
from src.gate08 import Additive
from src.live08 import decisions
from src.task import TaskModel
class TestV08(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=Stable()
        cls.root=ROOT/'test-seti'
        cls.ix,cls.t,cls.g,cls.y=load(cls.root,FRESH[0])
    def test_reference_count(self):
        self.assertEqual(sum(len(load(self.root,k)[0]) for k in COUNTS),1686)
    def test_delay_and_label(self):
        app=Production(self.m)
        for i,v in enumerate(self.g[0]):
            row=app.push(i*.1,v,.37)
            if row['state']=='selected':break
        self.assertEqual(row['past'],0)
        app.push((i+1)*.1,v,.38)
        self.assertFalse(app.cal.res)
        app.push((i+2)*.1,v,10)
        self.assertAlmostEqual(app.cal.res[0],10-row['estimate'])
        self.assertEqual(app.push((i+8)*.1,v,.4)['state'],'reset')
        self.assertFalse(app.cal.res)
    def test_never_read_after_decision(self):
        for g in self.g[:10]:
            a=decide(self.m,Additive(self.m.cfg),g)
            short=g[:20+a['slot']]
            self.assertEqual(a,decide(self.m,Additive(self.m.cfg),short))
    def test_all_committed_before_own_label(self):
        y=self.y[:17].copy()
        a=voyage(self.m,FRESH[0],(self.ix[:17],self.t[:17],self.g[:17],y))
        y[-1]+=100
        b=voyage(self.m,FRESH[0],(self.ix[:17],self.t[:17],self.g[:17],y))
        for field in ['slot','decision','upper','estimate','past']:
            self.assertEqual(a[-1][field],b[-1][field])
    def test_out_of_order(self):
        for bad in [math.nan,math.inf,-2.]:
            app=Production(self.m)
            self.assertEqual(app.push(.1,[0,0,1],bad)['state'],'reset')
            with self.assertRaises(ValueError):app.cal.observe(1.,bad)
    def test_cold_start(self):
        a=Additive(self.m.cfg);b=Calibration(self.m.cfg)
        for i in range(10):
            self.assertEqual(a.upper(.5),b.upper(.5))
            a.observe(.5,2.)
        self.assertEqual(a.upper(.5),2.)
        for i in range(40):a.observe(.5,.5)
        self.assertEqual(a.upper(.5),b.upper(.5))
    def test_raw_stream_and_timing(self):
        rng=np.random.default_rng(18)
        samples=((i/100,(0.,0.,9.81,*rng.normal(0,.07,3))) for i in range(1500))
        records=list(decisions(samples,self.m))
        self.assertEqual(len(records),130)
        self.assertEqual([r['past'] for r in records if r['state']=='selected'],[0,1,2])
    def test_cpu_matches_frozen_policy(self):
        ref=TaskModel()
        for g in self.g[:32]:
            np.testing.assert_allclose(ref.predict(g[:20])[0],self.m.scores(g[:20])[0],atol=1e-6)
    def test_axis_permutation(self):
        x=self.g[:20,:20];y=x[:,:,::-1]
        np.testing.assert_allclose(inputs(x,self.m.w)[0],inputs(y,self.m.w)[0],atol=2e-6)
    def test_fails_closed(self):
        with self.assertRaises(ValueError):Stable('gpu')
        with self.assertRaises(ValueError):Stable('tidl8','other')
    def test_contiguous_live_equivalence(self):
        app=Production(self.m)
        ref=voyage(self.m,FRESH[0],(self.ix[:42],self.t[:42],self.g[:42],self.y[:42]))
        for i,r in enumerate(ref):
            for j in range(50):
                g=self.g[i,j] if j<29 else np.zeros(3)
                rms=self.y[i,j-21] if 21<=j<=30 else .2
                step=app.push((50*i+j)*.1,g,float(rms))
                if step['state']=='selected':
                    self.assertEqual(step['slot'],r['slot'])
                    self.assertEqual(step['upper'],r['upper'])
                    self.assertEqual(step['past'],min(40,i))
