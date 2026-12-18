"""Partial-start safety gates and stream isolation."""
import sys
from pathlib import Path
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'training'))
from benek import PatternStart
from algila import CNN
from referans import ReferenceError
from saha_v5 import replay


def scene(y=150,seed=25):
    img=np.full((192,160,3),175,np.uint8)
    img[33:y]=np.random.default_rng(seed).integers(80,190,(y-33,160,1),dtype=np.uint8)
    img[y:y+3]=224
    return img


class PartialStart(unittest.TestCase):
    def test_gate(self):
        ref=PatternStart()
        for i in range(10):
            self.assertEqual(ref.add(scene(148-i),i/5),i+1)
            self.assertEqual(ref.ready,i==9)
        self.assertFalse(ref.samples)
        with self.assertRaises(ReferenceError):ref.add(scene(),2.)

    def test_no_pattern(self):
        ref=PatternStart()
        with self.assertRaises(ReferenceError):
            for i in range(10):ref.add(np.full((192,160,3),168,np.uint8),i/5)
        self.assertFalse(ref.ready)

    def test_low_pattern_only(self):
        ref=PatternStart()
        im=scene()
        im[:85]=136
        with self.assertRaises(ReferenceError):
            for i in range(10):ref.add(im,i/5)
        self.assertFalse(ref.ready)

    def test_unstable(self):
        ref=PatternStart()
        with self.assertRaises(ReferenceError):
            for i in range(10):ref.add(scene(seed=i),i/5)
        self.assertFalse(ref.ready)

    def test_clock(self):
        for bad in (-1,0,.01,1,np.nan,np.inf):
            ref=PatternStart()
            ref.add(scene(),0.)
            with self.assertRaises(ReferenceError):ref.add(scene(),bad)

    def test_no_mixing(self):
        with self.assertRaises(ValueError):replay(None,([scene()],[0.],15,12),True,partial=True)

    def test_still_partial(self):
        m=CNN('cpu')
        rows,s=replay(m,([scene()]*40,np.arange(40)/5,15,12),partial=True)
        self.assertEqual(s['cagrilar'],30)
        self.assertIsNone(s['ilk']['near'])
        self.assertIsNone(s['ilk']['limit'])
        self.assertTrue(all(r['cm'] is None for r in rows))

    def test_prefix(self):
        m=CNN('cpu')
        x=[scene(160-i) for i in range(80)]
        def trace(n):
            rows,_=replay(m,(x[:n],np.arange(n)/5,15,12),partial=True)
            return [(v['cm'],v['state'],v['eta']) for v in rows]
        first=trace(48)
        self.assertTrue(any(v[0] is not None for v in first))
        self.assertEqual(trace(80)[:len(first)],first)
