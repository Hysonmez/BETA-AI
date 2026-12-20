"""Paired decisions, causality, fail-closed operation and confusion counts."""
import unittest

import numpy as np
from src.approval import Planner
from src.approval_eval import compare, replay, score
from src.evaluate10 import Candidate, ROOT, UNSEEN, choose, measure, segment
from src.wave17 import Network


class FakeTiming:
    cfg = dict(floor=.04, slope=.16, margin=0, quantile=1.45)

    def __init__(self, speed=1.0):
        self.speed = speed

    def scores(self, g):
        return np.full(10, self.speed), 1.


class FakeWave:
    def __init__(self, status='normal'):
        self.status = status
        self.calls = 0

    def infer(self, g):
        self.calls += 1
        if self.status == 'error':
            raise RuntimeError('unavailable')
        a = np.ones((1, 31))
        a[0, 21] = dict(bad=.5, nan=np.nan, high=1.6).get(self.status, 1.2)
        return a


class TestApproval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = Network()
        cls.model = Candidate()
        cls.data = tuple(a[:44] for a in segment(ROOT/'test-seti', UNSEEN[0])[:4])

    def test_time_and_old_approvals_preserved(self):
        old = measure(self.model, 'case', self.data)
        new = replay(self.model, self.net, 'case', self.data)
        self.assertEqual(len(old), len(new))
        for a,b in zip(old,new):
            self.assertEqual(a['decision'], b['reference'])
            self.assertEqual(a['upper'], b['reference_upper'])
            for k in ('ix','slot','delay','measured','estimate','past'):
                self.assertEqual(a[k],b[k])
            self.assertEqual(b['decision']=='oner', b['upper'] <= 1.5)
            self.assertGreaterEqual(b['upper'], b['estimate'])

    def test_commitment_ignores_suffix(self):
        for g in self.data[2][:10]:
            r = choose(Planner(self.model, self.net), g)
            short = g[:r['slot']+20]
            self.assertEqual(choose(Planner(self.model,self.net), short), r)

    def test_future_targets_are_hidden(self):
        q = tuple(x.copy() for x in self.data)
        a = replay(self.model,self.net,'case',q)
        q[3][10:] = 9
        b = replay(self.model,self.net,'case',q)
        for i in range(11):
            for k in ('slot','decision','upper','reference','q'):
                self.assertEqual(a[i][k],b[i][k])

    def test_waves_once_per_request(self):
        aux=FakeWave()
        x = replay(self.model, aux, 'case', self.data)
        self.assertEqual(aux.calls,len(x))

    def test_either_veto(self):
        for v,mode in [(1.6,'normal'),(1.,'high')]:
            r=choose(Planner(FakeTiming(v),FakeWave(mode)),np.zeros((29,3)))
            self.assertEqual(r['decision'],'temkinli')
            self.assertFalse(r['fallback'])

    def test_fault_cannot_approve_or_calibrate(self):
        for mode in ('bad','nan','error'):
            app=Planner(FakeTiming(),FakeWave(mode))
            for i in range(20):
                row=app.push(.1*i,[0,0,0],0.)
            self.assertEqual(row['decision'],'temkinli')
            self.assertTrue(row['fallback'])
            self.assertIsNone(app.pending)
            self.assertIsNone(app.cal.wave.pending)
            self.assertFalse(app.cal.res)

    def test_t_plus_two_feedback_and_reset(self):
        app=Planner(FakeTiming(),FakeWave())
        for i in range(20):
            app.push(.1*i,[0,0,0],0.)
        self.assertIsNotNone(app.cal.wave.pending)
        app.push(2.,[0,0,0],8.)
        self.assertEqual(len(app.cal.wave.res),0)
        app.push(2.1,[0,0,0],1.)
        self.assertEqual(len(app.cal.wave.res),1)
        self.assertAlmostEqual(app.cal.wave.res[0],0)
        self.assertEqual(app.push(2.6,[0,0,0],0.)['state'],'reset')
        self.assertIsNone(app.cal.wave.pending)
        self.assertEqual(len(app.cal.wave.res),0)

    def test_missing_observation_rejected(self):
        app=Planner(FakeTiming(),FakeWave())
        r=choose(app,np.zeros((29,3)))
        with self.assertRaises(RuntimeError):
            choose(app,np.zeros((29,3)))
        app.cal.observe(r['estimate'],1.)
        with self.assertRaises(RuntimeError):
            app.cal.observe(r['estimate'],1.)

    def test_invalid_input(self):
        q = tuple(x.copy() for x in self.data)
        q[2][1,0,0] = np.nan
        with self.assertRaises(ValueError):
            replay(self.model,self.net,'case',q)

    def test_scoring(self):
        rows=[dict(measured=y,decision=m,delay=t,reference='temkinli',eligible=True)
              for y,m,t in [(1.5,'oner',.9),(1.51,'oner',.2),(.9,'temkinli',.1),
                            (2.,'temkinli',.3),(1.3,'oner',.901)]]
        s=compare(rows)
        self.assertAlmostEqual(s['confirmed']['f1'],2/3)
        self.assertEqual(s['strict_confirmed']['fp'],2)
        self.assertEqual(s['added'],dict(within=2,above=1))
        self.assertIsNone(s['reference']['precision'])
        self.assertIsNone(score(rows[3:4])['f1'])


if __name__ == '__main__':
    unittest.main()
