"""Regression checks for pauses, actual crossings and unavailable inputs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from cift_takip import PairTracker, SurfaceTracker, stopped, corroborate
from telemetri import packet


class Pauses(unittest.TestCase):
    def test_pause_and_resume(self):
        original, new = SurfaceTracker(12), PairTracker(12)
        pauses, recovered = [], []
        for i in range(210):
            t=i/5
            cm=6+.22*(min(20,t)+max(0,t-27))
            a,b = (tr.update(t,cm) for tr in (original,new))
            self.assertEqual(a['cm'],b['cm'])
            self.assertEqual(a['state']=='limit',b['state']=='limit')
            if b.get('plateau'):
                self.assertEqual(a['state'],'near')
                self.assertIsNone(a['eta'])
                self.assertEqual(b['state'],'steady')
                self.assertIsNone(b['eta'])
                pauses.append(t)
            if t>27 and b['state']=='near':
                recovered.append(t)
        self.assertEqual(len(pauses),1)
        self.assertTrue(20<pauses[0]<23)
        self.assertTrue(recovered)
        self.assertTrue(new.latch)

    def test_slow_growth_and_waves(self):
        import math
        for level in (lambda t:10.9+.03*t, lambda t:4+.22*t+.42*math.sin(t*4)):
            tr=PairTracker(12)
            states=[tr.update(i/5,level(i/5)) for i in range(225)]
            self.assertFalse(any(r.get('plateau') for r in states))
            self.assertTrue(any(r['state']=='near' for r in states))
            self.assertTrue(any(r['state']=='limit' for r in states))

    def test_sparse_or_wave(self):
        self.assertFalse(stopped([(i/5,10) for i in (0,1,2,3,7,8,9)],1.8))
        self.assertFalse(stopped([(i/5,10+.2*(i%2)) for i in range(10)],1.8))
        self.assertTrue(stopped([(i/5,10) for i in range(10)],1.8))

    def test_match_requires_both(self):
        self.assertIsNone(corroborate(None,{'aday_satir':32},15))
        self.assertIsNone(corroborate(12.5,{},15))
        self.assertIsNone(corroborate(12.5,{'aday_satir':44},15))
        self.assertEqual(corroborate(12.5,{'aday_satir':32},15),12.5)

    def test_secondary_cannot_raise_or_clear_alarm(self):
        for high in (False,True):
            tr=PairTracker(12)
            tr.update(0,12.4 if high else 11)
            tr.support.observe=Mock(return_value=12.5)
            r=tr.observe(.2,(None,0.,''),None,15,{'aday_satir':32})
            self.assertEqual(r['destek_cm'],12.5)
            self.assertIsNone(r['cm'])
            self.assertEqual(r['state'],'unseen')
            self.assertEqual(tr.latch,high)
            payload=packet(1,0,'camera',12,r,False,tr.latch)
            self.assertFalse(payload['valid'])
            self.assertFalse(payload['above'])
            self.assertIsNone(payload['level_cm'])
            self.assertEqual(len(tr.q),1)

    def test_conditional_forecasts(self):
        left,right=SurfaceTracker(12),PairTracker(12)
        left.forecast_cycles=right.forecast_cycles=True
        for i in range(460):
            t=i/5
            v=3+min(8,t//10+min(t%10,2)/2)
            self.assertEqual(left.update(t,v),right.update(t,v))
            self.assertEqual(left.conditional,right.conditional)
