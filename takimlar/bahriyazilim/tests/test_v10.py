import unittest
import numpy as np
from src.mission10 import Planner,VesselMargin,motion_scale
from src.live10 import blocks
from src.evaluate10 import Candidate,ROOT,segment,UNSEEN,choose
from src.profile10 import monitor

def samples(n=600):
    for i in range(n):
        yield i*.01,np.array([0,0,9.81,.001*(i%2),0.,0.])

class Test10(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=Candidate()
        cls.h=segment(ROOT/'test-seti',UNSEEN[0])[2][0]

    def test_motion_scale(self):
        g=self.h[:20]
        self.assertEqual(motion_scale(np.zeros_like(g)),.1)
        self.assertAlmostEqual(motion_scale(g),motion_scale(g[:,::-1]*[-1,1,-1]))
        with self.assertRaises(ValueError):motion_scale(g[:19])

    def test_delayed(self):
        p=Planner(self.m)
        for i in range(35):
            r=p.push(i*.1,[0,0,0],0.)
            if r['state']=='selected':at=i
            if i>=19 and 'at' in locals():self.assertEqual(len(p.cal.res),int(i>=at+2))
        p.reset()
        self.assertEqual(len(p.cal.res),0)
        with self.assertRaises(RuntimeError):p.cal.observe(0,0)

    def test_no_future(self):
        a=choose(Planner(self.m),self.h)
        self.assertEqual(a,choose(Planner(self.m),self.h[:20+a['slot']]))
        self.assertGreaterEqual(a['upper'],a['estimate'])

    def test_dropped_and_recovery(self):
        p=Planner(self.m)
        for i in range(20):p.push(i*.1,[0,0,0],0)
        self.assertEqual(p.push(2.5,[0,0,0],0)['state'],'reset')
        self.assertEqual(len(p.history),0)
        for i in range(19):self.assertNotEqual(p.push(3+i*.1,[0,0,0],0)['state'],'selected')
        self.assertIn(p.push(4.9,[0,0,0],0)['state'],('wait','selected'))

    def test_freeze(self):
        s=list(samples(260))
        for i in range(210,260):s[i]=(s[i][0],s[210][1])
        self.assertIn('donma',[b.get('fault') for b in blocks(s)])

    def test_bad_input(self):
        for x,reason in [(np.nan,'gecersiz'),(201,'aralik')]:
            s=list(samples())
            s[220][1][4]=x
            states=list(monitor(blocks(s),self.m))
            self.assertEqual(states[0]['reason'],reason)
            self.assertNotIn('selected',[r['state'] for r in states])

    def test_rewarm(self):
        s=list(samples(850))
        s[222][1][0]=np.inf
        z=list(monitor(blocks(s),self.m))
        self.assertEqual(z[0]['state'],'reset')
        events=[r for r in z if r['state']=='selected']
        self.assertTrue(events)
        self.assertGreaterEqual(events[0]['t']-z[0]['t'],3.99)

    def test_bad_model(self):
        class Bad:
            cfg=self.m.cfg
            def scores(self,g):return np.full(10,np.nan),1
        p=Planner(Bad())
        for i in range(30):
            r=p.push(i*.1,[0,0,0],0)
            if r['state']=='selected':
                self.assertEqual((r['decision'],r['cause']),('temkinli','model_fault'))
                return
        self.fail('fallback missing')

    def test_bound_history(self):
        p=Planner(self.m)
        for _ in range(46):
            r=choose(p,self.h)
            p.cal.observe(r['estimate'],r['estimate']+.2)
        self.assertEqual(len(p.cal.res),40)

class TestIMU(unittest.TestCase):
    def exercise(self, start, fail=False):
        from src.icm import Icm20948
        from unittest.mock import patch
        class Fake(Icm20948):
            def __init__(self):
                self.values={0:234,6:1,7:start,127:0}
            def oku(self, addr, uzunluk=1):
                return bytes([self.values.get(addr,0)])
            def yaz(self, addr, value):
                self.values[addr]=value
        f=Fake()
        with patch('src.icm.time.sleep'):
            try:
                with f.aktif():
                    self.assertEqual(f.oku(7)[0],0)
                    if fail:raise InterruptedError()
            finally:
                self.assertEqual(f.oku(7)[0],start)
                self.assertEqual(f.oku(127)[0],0)
    def test_restore(self):self.exercise(7)
    def test_keep(self):self.exercise(0)
    def test_interrupt(self):self.assertRaises(InterruptedError,self.exercise,7,True)
    def test_refuse_partial(self):self.assertRaises(RuntimeError,self.exercise,3)
