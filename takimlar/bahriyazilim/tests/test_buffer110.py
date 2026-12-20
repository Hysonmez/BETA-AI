"""Strict first hit and separate post-capture handoff, never an early offer."""
import csv
from dataclasses import replace
from hashlib import sha256
import json
import unittest

import numpy as np

from src.buffer110 import BufferedSelector, TelemetryFault
from training.buffer110 import DOC, ROOT, replay, duration100
from training.flow19 import continuous


TICK=10_000_000


def sample(i,speed):
    xyz=[0.,0.,0.]
    xyz[i%3]=speed
    return xyz


class Buffer(unittest.TestCase):
    def setUp(self):
        self.now=0
        self.app=BufferedSelector(clock_ns=lambda:self.now)

    def run_to(self,last,*,match=0,lag=0,step=TICK):
        for i in range(last+1):
            self.now=i*step+lag
            slot=(i-20)//10
            # Preparation and all later targets are quieter than the first hit.
            speed=(.1 if slot<0 or slot>match else 1.5 if slot==match else 2.)
            data=sample(i,speed)
            result=self.app.push(i,i*step,data,request=i==9)
            data[:]=[99.]*3
            if i<last:
                self.assertIsNone(result)
        return result

    def test_first_closed_exact_threshold_does_not_chase_later_low(self):
        r=self.run_to(39,match=1)
        self.assertEqual((r.slot,r.rms,r.ready_ns),(1,1.5,39*TICK))
        self.assertIsNone(self.app.take(replace(r)))
        w=self.app.take(r)
        self.assertEqual(w.start_seq,30)
        self.assertEqual(w.stamps_ns,tuple(i*TICK for i in range(30,40)))
        self.assertEqual(w.gyro,tuple(tuple(sample(i,1.5)) for i in range(30,40)))
        self.assertIsNone(self.app.take(r))
        for i in range(40,110):
            self.now=i*TICK
            self.assertIsNone(self.app.push(i,self.now,sample(i,.05)))

    def test_last_slot_metadata_with_request_expired(self):
        r=self.run_to(109,match=8)
        self.assertTrue(r.target_on_time)
        self.assertEqual(r.rms,1.5)
        self.assertFalse(r.request_on_time)
        self.assertIsNone(self.app.take(r))

    def test_deadline_is_inclusive_and_rechecked_at_take(self):
        for lag,extra,ok in ((0,0,True),(0,1,False),(1,0,False)):
            self.app.reset()
            r=self.run_to(99,match=7,lag=lag)
            self.assertEqual(r.request_on_time,not lag)
            self.now+=extra
            self.assertEqual(self.app.take(r) is not None,ok)

    def test_stale_or_superseded_non_transferable(self):
        for mode in ('timeout','next','backward','reset'):
            self.app.reset()
            r=self.run_to(29)
            if mode=='timeout':
                self.now+=100_000_001
            elif mode=='next':
                self.now+=TICK
                self.app.push(30,self.now,sample(30,1.))
            elif mode=='backward':
                self.now-=1
            else:
                self.app.reset()
            self.assertIsNone(self.app.take(r))

    def test_no_match_when_nine_targets_loud(self):
        r=self.run_to(109,match=9)
        self.assertEqual(r.slot,8)
        self.assertIsNone(r.rms)
        self.assertIsNone(self.app.take(r))

    def test_bad_packets_abort_entire_request(self):
        for seq,stamp,now,value in (
            (30,30,30,1.),(28,29,29,1.),(29,28,29,1.),(29,27,29,1.),
            (29,34,34,1.),(29,29,40,1.),(29,30,29,1.),(29,29,29,float('nan')),
            (29,29,29,float('inf')),(29,29,29,1001),(29,29,29,'0.1')):
            with self.subTest(seq=seq,stamp=stamp,now=now,value=value):
                self.run_to(28)
                self.now=now*TICK
                with self.assertRaises(TelemetryFault):
                    self.app.push(seq,stamp*TICK,sample(seq,value))
                self.assertIsNone(self.app.pending)
                self.assertFalse(self.app.history)

    def test_corrupt_payload_and_rewind(self):
        for raw in (None,{},[1,2],{0,1,2},b'000',{0:1.,1:2.,2:3.},[True,0,1]):
            with self.assertRaisesRegex(TelemetryFault,'sample'):
                self.app.push(0,0,raw)
        self.run_to(28)
        self.now-=1
        with self.assertRaisesRegex(TelemetryFault,'clock'):
            self.app.push(29,29*TICK,sample(29,1.))

    def test_warmup_overlap_bad_cadence_or_frozen(self):
        with self.assertRaisesRegex(TelemetryFault,'warming'):
            self.app.push(0,0,(0,1,0),request=True)
        self.run_to(18)
        self.now=19*TICK
        with self.assertRaisesRegex(TelemetryFault,'busy'):
            self.app.push(19,19*TICK,sample(19,1.),request=True)
        for step in (3_999_999,16_000_001):
            with self.assertRaisesRegex(TelemetryFault,'cadence'):
                self.run_to(10,step=step)
        for period in (1,10):
            with self.assertRaisesRegex(TelemetryFault,'frozen'):
                for i in range(40):
                    self.now=i*TICK
                    self.app.push(i,self.now,(i%period,0.,.5))

    def test_real_gyro_replay_and_saved_fingerprints(self):
        meta=json.loads((DOC/'summary.json').read_text())
        for path,digest in meta['sha256'].items():
            self.assertEqual(sha256((ROOT/path).read_bytes()).hexdigest(),digest)
        with (DOC/'requests.csv').open() as f:
            rows={(r['voyage'],int(r['request_block'])):r for r in csv.DictReader(f)}
        self.assertEqual(len(rows),173)
        hits=sent=interruptions=resets=0
        for k,ix,t,x in continuous():
            results,faults,_=replay(ix,t,x)
            interruptions+=sum(f['interrupted'] for f in faults)
            resets+=len(faults)
            for b in ix:
                seq=int(b)*10+9
                r,w=results[seq]
                row=rows[k,b]
                blocks=x[seq+11:seq+101].astype('d').reshape(9,10,3)
                rms=np.sqrt(np.sum(blocks**2,axis=2).mean(axis=1))
                expected=np.flatnonzero((rms<=1.5)&(t[seq+20:seq+101:10]-t[seq+20]<=900_000_000))
                self.assertEqual(r.rms is not None,bool(len(expected)))
                self.assertEqual(int(w is not None),int(row['delivered']))
                if len(expected):
                    hits+=1
                    self.assertEqual(r.slot,expected[0])
                    self.assertAlmostEqual(r.rms,rms[r.slot],places=9)
                    self.assertEqual(w is not None,r.end_ns-t[seq]<=900_000_000)
                if w is not None:
                    sent+=1
                    np.testing.assert_array_equal(w.gyro,blocks[r.slot])
                    self.assertAlmostEqual(duration100(t,x,w.start_seq),
                                           float(row['weighted_start_100ms']),places=8)
        self.assertEqual((hits,sent,resets,interruptions),(19,17,1,0))


if __name__=='__main__':
    unittest.main()
