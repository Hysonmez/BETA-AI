"""No jump to the future, no second authorisation, no implicit mode switch."""
import unittest
from unittest.mock import Mock
import numpy as np
from src.upgrade20 import Team,Delivery,regime
from training.import_voyage20 import aggregate,segments
from training.continuous110 import continuous

def ctx(data):
    return data[:,:3].astype('d').reshape(20,10,3).mean(1)

def forecast(ok=False):
    return dict(estimate=1.,upper=1.2,permit=ok,score=.96 if ok else .12)

class Trial(unittest.TestCase):
    def setUp(self):
        self.team=Team()
        self.x=np.random.default_rng(54).normal(0,.01,(280,6))
        self.x[:,0]+=4.
        self.x[:,5]+=9.81

    def step(self,j):
        x=self.x[10*j:10*j+200]
        return self.team.step(ctx(x),j,six=x)

    def test_at_most_one(self):
        self.team.detector.infer=Mock(return_value=forecast(True))
        chosen=[]
        for j in range(9):
            e=self.step(j)
            if e['state']=='selected':chosen.append(e)
            if all(self.team.decisions):break
        self.assertEqual(len(chosen),1)
        self.assertEqual(chosen[0]['slot'],0)
        self.assertEqual(self.team.detector.infer.call_count,1)
        self.team.finish([4.]*5,[.0]*5)

    def test_wait_then_confirm_last(self):
        self.team.detector.infer=Mock(side_effect=[forecast() for _ in range(8)]+[forecast(True)])
        for j in range(8):self.assertEqual(self.step(j)['state'],'wait')
        last=self.step(8)
        self.assertEqual((last['slot'],last['decision']),(8,'oner'))
        self.assertTrue(all(self.team.decisions))
        with self.assertRaises(ValueError):self.team.finish([4.]*4,[.0]*4)

    def test_abstain_is_not_rewind(self):
        self.team.detector.infer=Mock(return_value=forecast())
        rows=[self.step(j) for j in range(9)]
        self.assertEqual(rows[-1]['decision'],'temkinli')
        self.assertEqual(rows[-1]['slot'],8)
        self.assertEqual(sum('passive_slot' in r for r in rows),1)
        self.assertEqual(sum(r['state']=='selected' for r in rows),1)

    def test_changed_input_fails_closed(self):
        self.step(0)
        self.x[22,4]+=1
        with self.assertRaises(ValueError):self.step(1)
        self.assertFalse(self.team.active)

    def test_nan(self):
        self.x[0,4]=np.nan
        with self.assertRaises(ValueError):self.step(0)

    def test_failure(self):
        self.team.detector.infer=Mock(side_effect=RuntimeError())
        with self.assertRaises(ValueError):self.step(0)
        self.assertFalse(self.team.active)
        self.assertFalse(any(self.team.decisions))

    def test_no_switch(self):
        self.step(0)
        with self.assertRaises(ValueError):self.team.step(ctx(self.x[10:210]),1)

    def test_prefix(self):
        row=self.step(0)
        self.team.reset()
        self.x[200:,:]=np.nan
        self.assertEqual(row,self.step(0))

    def test_dropouts(self):
        t=np.arange(16,dtype=np.int64)*25
        t=np.delete(t,5)
        a=np.ones((len(t),6))
        ticks,v=aggregate(t,a)
        self.assertEqual(list(segments(ticks)),[(0,1),(1,3)])
        np.testing.assert_allclose(v[:,0],180/np.pi)

    def test_guard(self):
        sensor=Delivery(clock_ns=lambda:999_999_999_999)
        for i in range(12):sensor.push_imu(i,int(i*1e8),self.x[i*10:i*10+10])
        r=sensor.push_imu(14,1_400_000_000,self.x[140:150])
        self.assertEqual(r['state'],'reset')
        self.assertIsNone(sensor._bookmark)
        self.assertFalse(sensor.take(r))

    def test_no_bad_mode(self):
        with self.assertRaises(ValueError): Team(profile='unsafe')

    def test_strict_never_weakens_new_criterion(self):
        team=Team(profile='strict')
        for _,_,t,x in continuous():
            for i in range(200,len(x),250):
                a=x[i-200:i]
                rough,last=regime(a)
                if rough and last<=6:
                    d=team.detector.infer(a)
                    if d['permit']:
                        self.assertGreaterEqual(d['score'],.75)
                        self.assertTrue(self.team.detector.infer(a)['permit'])

if __name__=='__main__':unittest.main()
