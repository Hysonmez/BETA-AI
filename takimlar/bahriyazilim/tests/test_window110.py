"""Closed interval, timestamp and delivery contract for the rolling recorder."""
from dataclasses import replace
import hashlib
import json
import math
import unittest

from src.window110 import RollingSelector, TelemetryFault, DURATION_NS
from training.flow19 import continuous, ROOT
from training.window110 import DOC, run


T=10_000_000


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.now=0
        self.app=RollingSelector(clock_ns=lambda:self.now)

    def push(self,i,power=1.,*,stamp=None,lag=0):
        t=i*T if stamp is None else stamp
        self.now=t+lag
        xyz=[0.,0.,0.]
        xyz[i%3]=power
        event=self.app.push(i,t,xyz,request=i==9)
        xyz[:]=[99.]*3
        return event

    def test_no_preparation_or_future_and_single_delivery(self):
        for i in range(30):
            self.assertIsNone(self.push(i,800. if i<20 else 1.5))
        r=self.push(30,1.5)
        self.assertEqual((r.checked,r.rms10,r.weighted),(1,1.5,1.5))
        self.assertIsNone(self.app.take(replace(r)))
        w=self.app.take(r)
        self.assertEqual((w.start_seq,w.begin_ns,w.duration_ns),(20,20*T,DURATION_NS))
        self.assertEqual(w.gyro[-1],(1.5,0.,0.))
        self.assertIsNone(self.app.take(r))
        for i in range(31,90):
            self.assertIsNone(self.push(i,.001))

    def test_loud_hold_anchor_and_loud_closing_sample_each_block_release(self):
        for loud,first in ((20,31),(30,41)):
            self.app.reset()
            for i in range(first):
                self.assertIsNone(self.push(i,9. if i==loud else 1.))
            self.assertEqual(self.push(first).end_seq,first)

    def test_partial_hold_at_start_and_zero_duration_for_closing_packet(self):
        for i in range(30):
            self.assertIsNone(self.push(i,2. if i==20 else 1.))
        r=self.push(30,.1,stamp=30*T+T//2)
        self.assertAlmostEqual(r.weighted,math.sqrt(.05*4+.95))
        self.assertAlmostEqual(r.rms10,math.sqrt(.901))
        self.assertEqual(self.app.take(r).begin_ns,20*T+T//2)

    def test_cadence_extremes_support_exact_100ms(self):
        for interval,end in ((4_000_000,45),(16_000_000,29)):
            self.app.reset()
            for i in range(end):
                self.assertIsNone(self.push(i,stamp=i*interval))
            r=self.push(end,stamp=end*interval)
            w=self.app.take(r)
            self.assertEqual(w.duration_ns,DURATION_NS)
            self.assertEqual(w.start_seq,20)
            self.assertEqual((r.weighted,r.rms10),(1.,1.))

    def test_deadline_includes_handoff(self):
        for lag,handoff,ok in ((0,0,True),(0,1,False),(1,0,False)):
            self.app.reset()
            for i in range(99):
                self.assertIsNone(self.push(i,8. if i<89 else 1.,lag=lag))
            r=self.push(99,lag=lag)
            self.assertIsNotNone(r)
            self.now+=handoff
            self.assertEqual(self.app.take(r) is not None,ok)

    def test_timeout_and_late_restart(self):
        for i in range(100):
            self.assertIsNone(self.push(i,4.))
        r=self.push(100,4.)
        self.assertFalse(r.usable)
        self.assertIsNone(self.app.take(r))
        self.app.reset()
        for i in range(23):
            self.push(i)
        self.now=99*T
        self.assertFalse(self.app.expire())
        self.now+=1
        self.assertTrue(self.app.expire())
        self.assertFalse(self.app.history)
        self.assertFalse(self.app._raw)

    def test_fault_discards_partial_holds(self):
        for sample,stamp,lag in ((31,31,0),(30,29,0),(30,35,0),(30,30,11)):
            for i in range(30):
                self.assertIsNone(self.push(i))
            with self.assertRaises(TelemetryFault):
                self.push(sample,stamp=stamp*T,lag=lag*T)
            self.assertIsNone(self.app.pending)
            self.assertFalse(self.app._raw)

    def test_same_physical_requests_with_distinct_audit(self):
        streams=list(continuous())
        rows,summary=run(streams)
        stored=json.loads((DOC/'summary.json').read_text())
        for key,digest in stored.pop('sha256').items():
            self.assertEqual(hashlib.sha256((ROOT/key).read_bytes()).hexdigest(),digest)
        self.assertEqual(summary,stored)
        self.assertEqual((len(rows),summary['delivered'],summary['durations_ms']),(173,16,[100.]))
        self.assertEqual(summary['audit']['rolling_only'],[['DMIAN-04',269]])
        self.assertTrue(all(0<=r['handoff_wait_ms']<=900 for r in rows if r['delivered']))
        delayed,d=run(streams,20,5)
        self.assertEqual(d['delivered'],15)
        for a,b in zip(rows,delayed):
            if b['delivered']:
                self.assertEqual(a['end_offset'],b['end_offset'])
                self.assertAlmostEqual(b['handoff_wait_ms']-a['handoff_wait_ms'],25.)


if __name__=='__main__':
    unittest.main()
