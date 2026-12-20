"""Black-box regression suite for the online STABIL delivery boundary.

Run with PYTHONPATH=. python -B -m unittest discover -s tests -p test_stream21.py
from the team folder. Synthetic clocks test logical deadlines, not hardware speed.
"""
import importlib
import sys
import unittest

import numpy as np
from training.continuous110 import continuous

API = importlib.import_module('src.upgrade21').Delivery
DT = 100_000_000
TRACE = ('state','decision','slot','request_seq','passive_target','passive_slot',
         'target_seq','settled','estimate','upper','source20','source21',
         'reason','model','transition_calls','cal_count','samples','score')

def calm(n=201):
    x=np.random.default_rng(44).normal(0,.09,(n,10,6))
    x[:,:,5]+=9.8
    return x

def fingerprint(row):
    return tuple(str(row[k]) if k in row else None for k in TRACE)

class Runner:
    def __init__(self):
        self.now=0
        self.api=API(clock_ns=lambda:self.now)

    def push(self,k,x,request=False,elapsed=0):
        t=(k+1)*DT
        self.now=t+elapsed
        return self.api.push_imu(k,t,x,request)

    def next_positive(self):
        for k,x in enumerate(calm()):
            r=self.push(k,x,k%50==19)
            if r.get('decision')=='oner':
                assert r['state']=='selected'
                return k,r
        raise AssertionError('No positive even on synthetic quiet stream')

    def stream(self,blocks,*,mutate=False):
        rows=[]
        for k,b in enumerate(blocks):
            data=b.copy()
            r=self.push(k,data,k%50==19)
            if mutate:data.fill(np.nan)
            assert r['state'] not in ('aborted','reset'),r
            if k%50==19:assert r.get('incoming')=='accepted',r
            rows.append(fingerprint(r))
            if r.get('decision')=='oner':assert self.api.take(r)
        return rows

class BlackBox(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.boats=[x[:8000].reshape(-1,10,6) for _,_,_,x in continuous()]

    def test_borrowed_input_buffer(self):
        a=Runner().stream(self.boats[0])
        b=Runner().stream(self.boats[0],mutate=True)
        self.assertEqual(a,b)

    def test_explicit_reset_is_cold_boot(self):
        r=Runner()
        for x in self.boats[:2]:r.stream(x);r.api.reset()
        self.assertEqual(r.stream(self.boats[-1]),Runner().stream(self.boats[-1]))

    def test_stale_ticket_on_reset(self):
        r=Runner()
        _,p=r.next_positive()
        r.api.reset()
        self.assertFalse(r.api.take(p))
        self.assertEqual(r.stream(self.boats[0][:150]),Runner().stream(self.boats[0][:150]))

    def test_discontinuity_forgets_previous_vessel(self):
        r=Runner()
        r.stream(self.boats[1])
        k=len(self.boats[1])+1
        bad=r.push(k,self.boats[0][0])
        self.assertEqual(bad['state'],'reset')
        self.assertEqual(r.stream(self.boats[-1]),Runner().stream(self.boats[-1]))

    def test_bad_data_clears_pending_ticket(self):
        r=Runner()
        k,p=r.next_positive()
        for f in [np.nan,np.inf]:
            a=self.boats[0][0].copy()
            a[0,5]=f
            bad=r.push(k+1,a)
            self.assertEqual(bad['state'],'reset')
            self.assertFalse(r.api.take(p))
        for k,x in enumerate(calm(19)):
            e=r.push(k,x,True)
            self.assertEqual(e['state'],'warming')
            self.assertNotIn('passive_reading',e)

    def test_expired_changed_deadline_is_still_expired(self):
        r=Runner()
        k,p=r.next_positive()
        self.assertEqual(p['target_seq'],k+2)
        self.assertLessEqual(p['release_by_ns'],(k+1)*DT+20_000_000)
        r.now=p['release_by_ns']+1
        p['release_by_ns']+=10*DT
        self.assertFalse(r.api.take(p))
        self.assertFalse(r.api.take(p))

    def test_unique_ticket_and_clock_cutoff(self):
        r=Runner()
        k,p=r.next_positive()
        self.assertFalse(r.api.take(dict(p)))
        r.now=p['release_by_ns']
        self.assertTrue(r.api.take(p))
        self.assertFalse(r.api.take(p))

    def test_clock_rollback_is_cold_boot(self):
        r=Runner()
        _,p=r.next_positive()
        r.now-=1
        self.assertFalse(r.api.take(p))
        self.assertEqual(r.stream(self.boats[-1][:150]),Runner().stream(self.boats[-1][:150]))

    def test_second_request_while_target_pending(self):
        r=Runner()
        k,p=r.next_positive()
        z=r.push(k+1,calm()[k+1],True)
        self.assertEqual(z.get('incoming'),'busy')
        self.assertNotIn('settled',z)
        self.assertFalse(r.api.take(p))

    def test_future_suffix_does_not_change_decision(self):
        # The first request closes before either modified suffix could be seen.
        x=calm(100)
        a=Runner()
        k,p=a.next_positive()
        self.assertLess(k,98)
        snapshot=fingerprint(p)
        for scale in (.01,200.):
            b=Runner()
            z=x.copy()
            z[k+1:,:,:3]*=scale
            for j,block in enumerate(z[:k+1]):row=b.push(j,block,j%50==19)
            self.assertEqual(fingerprint(row),snapshot)
            for j in range(k+1,k+3):b.push(j,z[j])
            self.assertEqual(fingerprint(row),snapshot)

    def test_reject_repeated_fifo(self):
        r=Runner()
        x=calm(1)[0]
        for k in range(4): row=r.push(k,x)
        self.assertEqual(row['state'],'reset')
        self.assertEqual(r.stream(self.boats[2][:150]),Runner().stream(self.boats[2][:150]))

    def test_settlement_not_before_public_target(self):
        # Continuous real motion. Gaps, overlapping requests and hardware
        # latencies are tested separately, not injected into these traces.
        for boat in self.boats:
            r=Runner()
            active=selected=passive=None
            for k,x in enumerate(boat):
                row=r.push(k,x,k%50==19)
                if row.get('settled'):
                    self.assertIsNotNone(selected)
                    self.assertIsNotNone(passive)
                    self.assertGreaterEqual(k,max(passive,selected))
                    active=selected=passive=None
                if row.get('incoming')=='accepted':
                    self.assertIsNone(active)
                    active=k
                if 'passive_target' in row:
                    self.assertIsNone(passive)
                    self.assertEqual(row['passive_target'],k+2)
                    passive=k+2
                if row['state']=='selected':
                    self.assertIsNone(selected)
                    self.assertEqual(row['request_seq'],active)
                    self.assertEqual(row['slot'],k-active)
                    self.assertEqual(row['target_seq'],k+2)
                    selected=k+2
                if row.get('decision')=='oner':
                    self.assertEqual(row['state'],'selected')
                    self.assertTrue(r.api.take(row))

if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
