"""Causal display supplements are independent from threshold decisions."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from sureklilik import LineSupport


def frame(y, count=10):
    a=np.full((192,160,3),120,np.uint8)
    a[y-1:y+2,:16*count]=185
    return a


class SupportTest(unittest.TestCase):
    def setUp(self):
        self.support=LineSupport()
        self.info=dict(isik=10.,dy=0)
        self.miss=dict(cm=None,state='unseen',note='Ortak yüzey çizgisi bulunamadı')
        for i in range(4):
            assert self.support.observe(frame(96),dict(cm=7.5),15,i*.2,self.info) is None

    def test_current_image_and_no_feedback(self):
        r=self.miss.copy()
        self.assertAlmostEqual(self.support.observe(frame(93),r,15,.8,self.info),7.734)
        self.assertEqual(r,self.miss)
        self.assertIsNone(self.support.observe(frame(85),r,15,1.,self.info))
        self.assertEqual(self.support.observe(frame(96),r,15,1.2,self.info),7.5)
        self.assertIsNone(self.support.observe(frame(96),r,15,1.4,self.info))

    def test_occlusion_and_insufficient_strips(self):
        for n in (0,3,5):
            self.assertIsNone(self.support.observe(frame(96,n),self.miss,15,.8+n*.01,self.info))

    def test_rejected_or_missing_history(self):
        self.assertIsNone(LineSupport().observe(frame(96),self.miss,15,.8,self.info))
        self.assertIsNone(self.support.observe(frame(96),dict(self.miss,note='Arka plan değişti'),15,.8,{}))
        self.assertIsNone(self.support.observe(frame(96),self.miss,15,1.,self.info))

    def test_time_discontinuity(self):
        self.assertIsNone(self.support.observe(frame(96),self.miss,15,4.,self.info))
        self.assertIsNone(self.support.observe(frame(96),self.miss,15,.8,self.info))
