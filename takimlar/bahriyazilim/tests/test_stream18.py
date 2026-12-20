"""Streaming contract tests. No clock sleeps or physical actuator."""
import unittest
import numpy as np
from src.stream18 import Delivery
from src.ensemble18 import Team
from src.route18 import Router
from src.mission09 import Profile


class Fake:
    profile=Profile(1,8,1.5)

    def __init__(self,target=0,ok=True):
        self.target=target
        self.ok=ok
        self.cal=self
        self.reset()

    def reset(self):
        self.res=[]

    def observe(self,mu,value):
        self.res.append(value)

    def evaluate(self,h,j):
        return dict(state='selected' if j==self.target else 'wait',decision='oner' if self.ok else 'temkinli',
                    fallback=False,slot=j,estimate=.2,upper=.4 if self.ok else 2.)


class Streaming(unittest.TestCase):
    def setup_device(self,slots=(0,4,8)):
        self.models=[Fake(s) for s in slots]
        self.now=0
        self.dev=Delivery(clock_ns=lambda:self.now,team=Team(self.models))
        for j in range(19):
            self.send(j)

    def setUp(self):
        self.setup_device()

    def send(self,n,want=False,rms=.6,lag=0,g=(0.,.25,0.),step=100000000):
        stamp=step*n
        self.now=stamp+lag
        return self.dev.push(n,stamp,g,rms,want)

    def test_observe_all_only_after_latest_target(self):
        row=self.send(19,True)
        self.assertEqual(row['target_seq'],21)
        self.assertTrue(self.dev.take(row))
        for n in range(20,29):
            r=self.send(n,n==22,rms=n/10)
            if n==21:self.assertEqual(r['observed_seq'],21)
            if n==22:self.assertEqual(r['incoming'],'busy')
            self.assertFalse(self.dev.team.router.history)
        self.assertTrue(self.send(29,rms=2.9)['settled'])
        self.assertEqual([m.res for m in self.models],[[2.1],[2.5],[2.9]])
        self.assertEqual(len(self.dev.team.router.history),1)

    def test_exact_object_and_one_release(self):
        r=self.send(19,True)
        self.assertFalse(self.dev.take(dict(r)))
        self.assertTrue(self.dev.take(r))
        self.assertFalse(self.dev.take(r))

    def test_delivery_expiry(self):
        r=self.send(19,True)
        self.now+=20000001
        self.assertFalse(self.dev.take(r))

    def test_step_exceeds_preparation(self):
        r=self.send(19,True,lag=20000001)
        self.assertEqual(r['state'],'aborted')
        self.assertFalse(self.dev.take(r))

    def test_deadline(self):
        self.setup_device((8,8,8))
        for i in range(19,28):
            # monotone but 120 ms cadence, 960 ms total
            self.now=1800000000+(i-18)*120000000
            r=self.dev.push(i,self.now,[0,0,0],.1,i==19)
        self.assertEqual(r['state'],'aborted')
        self.assertEqual(r['reason'],'deadline')
        self.assertFalse(self.dev.take(r))

    def test_invalid_sample(self):
        for g in ([0,np.nan,1],[0,0,1],[0,1]):
            self.setup_device()
            self.assertEqual(self.send(19,True,g=g)['state'],'reset')

    def test_lost_target(self):
        r=self.send(19,True)
        self.assertEqual(self.send(21)['state'],'reset')
        self.assertFalse(self.dev.take(r))
        self.assertIsNone(self.dev.team.router.pending)
        self.assertEqual(self.send(22,True)['state'],'warming')

    def test_clock_reverses(self):
        r=self.send(19,True)
        self.now-=1
        self.assertFalse(self.dev.take(r))
        self.assertIsNone(self.dev.team.router.pending)

    def test_fault_resets_all(self):
        def fail(*args):
            raise RuntimeError('bad inference')
        self.models[1].evaluate=fail
        r=self.send(19,True)
        self.assertEqual(r['state'],'reset')
        self.assertFalse(self.dev.take(r))
        self.assertIsNone(self.dev.team.router.pending)

    def test_prevent_duplicate_or_shadow_release(self):
        r=self.send(19,True)
        self.send(20)
        self.assertFalse(self.dev.take(r))
        for n in range(21,30):
            other=self.send(n)
            self.assertNotEqual(other['state'],'selected')
            self.assertFalse(self.dev.take(other))

    def test_finish_and_restart_same_block(self):
        self.setup_device((0,0,0))
        self.send(19,True)
        self.send(20)
        row=self.send(21,True)
        self.assertTrue(row['settled'])
        self.assertEqual(row['incoming'],'accepted')
        self.assertEqual(self.dev.team.route['past'],1)
        self.assertEqual(row['observed_seq'],21)

    def test_bad_expert(self):
        original=self.models[0].evaluate
        self.models[0].evaluate=lambda h,j:dict(original(h,j),estimate=-1.)
        self.assertEqual(self.send(19,True)['state'],'reset')


if __name__=='__main__':
    unittest.main()
