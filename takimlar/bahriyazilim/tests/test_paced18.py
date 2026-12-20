"""Equivalence, scheduling limits and causal replay tests for the live adapter."""
import unittest
import numpy as np
from src.paced18 import Scheduled, PacedDelivery
from src.route18 import Router
from src.stream18 import Delivery
from src.mission09 import Profile


class Watch:
    profile=Profile(1,8,1.5)

    def __init__(self,when,yes=True):
        self.when,self.yes=when,yes
        self.cal=self
        self.reset()

    def reset(self):
        self.res=[]
        self.inputs=[]

    def evaluate(self,h,j):
        self.inputs.append(h.copy())
        return dict(slot=j,estimate=1.,upper=1.2 if self.yes else 1.7,
                    state='selected' if j==self.when else 'wait',fallback=False,
                    decision='oner' if self.yes else 'temkinli')

    def observe(self,mu,y):
        self.res.append(y)


class Choice(Router):
    def __init__(self,m):
        self.m=m
        super().__init__()

    def begin(self,h):
        r=super().begin(h)
        r['model']=self.m
        return r


class PacedTests(unittest.TestCase):
    def run_stream(self,pick,slots,yes=(True,True,True),gap=None):
        models=[Watch(t,s) for t,s in zip(slots,yes)]
        team=Scheduled(models,Choice(pick))
        clock=[0]
        device=Delivery(team=team,clock_ns=lambda:clock[0])
        events=[]
        for n in range(50):
            if n==gap:continue
            clock[0]=n*100000000
            g=np.array([n*.01,0,0])
            row=device.push(n,clock[0],g,n*.1,n==19)
            if row['state']=='selected':
                events.append((n,row,device.take(row)))
            if row['state']=='shadow':
                self.assertFalse(device.take(row))
        return team,events

    def test_worst_case_finishes_in_budget(self):
        team,events=self.run_stream(0,[8,8,8])
        self.assertEqual(team.index,27)
        self.assertFalse(team.active)
        self.assertEqual(len(events),1)
        self.assertEqual(events[0][0],27)
        self.assertTrue(events[0][2])
        for m in team.models:
            self.assertEqual(len(m.inputs),9)
            self.assertAlmostEqual(m.res[0],2.9)
            for j,h in enumerate(m.inputs):
                np.testing.assert_allclose(h[:,0],np.arange(j,j+20)*.01,atol=1e-7)

    def test_maturity_and_slots(self):
        for i in range(3):
            for slots in ([0,0,0],[8,1,4],[0,8,7],[4,8,2]):
                team,events=self.run_stream(i,slots)
                self.assertEqual(events[0][0],19+slots[i])
                self.assertEqual(len(team.router.history),1)
                for slot,m in zip(slots,team.models):
                    self.assertAlmostEqual(m.res[0],(21+slot)*.1)

    def test_agreement_release_and_abstention(self):
        for reference,safe in [(1,False),(0,True),(2,True)]:
            _,events=self.run_stream(1,[reference,1,8],[False,True,True])
            self.assertEqual(events[0][2],safe)
            self.assertEqual(events[0][1]['veto'],not safe)

    def test_shadow_cancelled_by_break(self):
        team,ev=self.run_stream(0,[0,8,8],gap=24)
        self.assertEqual(len(ev),1)
        self.assertFalse(team.active)
        self.assertFalse(team.router.history)
        self.assertFalse(team.cache)

    def test_copy_capture(self):
        m=[Watch(0),Watch(0),Watch(0)]
        team=Scheduled(m)
        h=np.ones((20,3))
        team.step(h,0)
        h.fill(8)
        team.step(h,1)
        self.assertEqual(float(m[1].inputs[0].max()),1.)

    def test_stream_default_is_paced(self):
        self.assertIsInstance(PacedDelivery().team,Scheduled)


if __name__=='__main__':
    unittest.main()
