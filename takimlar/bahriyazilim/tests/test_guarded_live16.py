"""Synthetic protocol checks only. These fixtures are excluded from measured results."""
import unittest
from unittest.mock import patch
from training.guarded_live16 import observe,summary
from src.guard16 import GuardedPlanner

class SampleClock:
    def __init__(self):
        self.stamp=0
    def now(self):
        return self.stamp
    def values(self,drop=None,n=2700):
        for i in range(n):
            self.stamp=(i+1)*10_000_000
            val=[0,0,9.81,.02*(i%2),-.02,.03*(i%7)]
            yield self.stamp/1e9,val,.38,self.stamp-380000,int(i==drop)

class Instrument(unittest.TestCase):
    def trial(self,drop=None):
        clock=SampleClock()
        with patch('training.guarded_live16.time.monotonic_ns',clock.now):
            return list(observe(clock.values(drop),GuardedPlanner(clock_ns=clock.now)))
    def test_delivery(self):
        events=self.trial()
        s=summary(events)
        self.assertEqual(s['accepted_requests'],5)
        self.assertEqual(s['verified'],5)
        self.assertEqual(s['observed_within'],5)
        self.assertEqual(s['invalid_delivered'],0)
        self.assertAlmostEqual(s['last_sample_ms']['p95'],.38)
        self.assertEqual([e['epoch'] for e in events if e['event']=='calibration'],[0])
    def test_tick_gap(self):
        events=self.trial(375)
        self.assertEqual([e['epoch'] for e in events if e['event']=='calibration'],[0,1])
        self.assertEqual(summary(events)['events']['reset'],1)
        self.assertTrue(all(e['epoch']==1 for e in events if 'evidence' in e))
    def test_tick_in_initialization(self):
        events=self.trial(150)
        self.assertEqual([e['epoch'] for e in events if e['event']=='calibration'],[1])
        self.assertEqual(summary(events)['events']['reset'],1)

if __name__=='__main__':unittest.main()
