import unittest
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'training')]
from gecis_kiyas import evaluate,extra,TransitionCNN
from gecis import transition,aligned
from aqua import Detector


class WingTests(unittest.TestCase):
    def test_flat_or_too_bright(self):
        a=np.full((47,3),185.)
        self.assertEqual(transition(a),0)
        a[24:]-=[40,28,21]
        a[20:23]+=35
        self.assertEqual(transition(a),0)

    def test_edges_and_minimum_support(self):
        a=np.full((192,160,3),210,np.uint8)
        for row,n in [(8,10),(95,4),(185,10)]:
            z=np.zeros((192,10))
            z[row,:n]=5
            self.assertEqual(aligned(a,z,row),0)

    def test_regression_and_recovery(self):
        net=Detector('cpu')
        self.assertIsInstance(net,TransitionCNN)
        rows=evaluate('repeat54',lambda:extra(71503823),net)['rows']
        self.assertEqual(net.calls,288)
        self.assertTrue(all(now==0 for _,now in rows['golge']))
        for group in ('bulanik','parlak'):
            self.assertTrue(all(now==1 for old,now in rows[group] if old==1))
        self.assertEqual(rows['bulanik'][21],[0,1])

    def test_immutable_input(self):
        _,im,_=next(extra(2155))
        copy=im.copy()
        net=Detector('cpu')
        net.measure(im,16)
        np.testing.assert_array_equal(im,copy)
        self.assertEqual(net.calls,1)
