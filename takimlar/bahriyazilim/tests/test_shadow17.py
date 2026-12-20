import unittest
import numpy as np
from training.shadow17 import Selector, stream


class TestShadow(unittest.TestCase):
    def setUp(self):
        self.rows=np.zeros((80,3,10),dtype=float)
        self.rows[:,:,0]=np.arange(80)[:,None]*50
        self.rows[:,:,6]=[3.,.5,2.]

    def test_cold_and_causal(self):
        a=stream(self.rows)
        np.testing.assert_array_equal(a[:10],0)
        np.testing.assert_array_equal(a[10:],1)
        self.rows[31:,:,6]=[.1,10,4]
        b=stream(self.rows)
        np.testing.assert_array_equal(a[:32],b[:32])
        self.assertEqual(b[-1],0)

    def test_reset_gap(self):
        self.rows[28:,:,0]+=50
        chosen=stream(self.rows)
        np.testing.assert_array_equal(chosen[28:38],0)
        self.assertEqual(chosen[38],1)

    def test_reject_overlap(self):
        self.rows[21,:,0]-=30
        with self.assertRaises(ValueError):
            stream(self.rows)

    def test_reject_unmatched(self):
        self.rows[15,1,0]+=1
        with self.assertRaises(ValueError):
            stream(self.rows)

    def test_maturity(self):
        selector=Selector()
        selector.start()
        with self.assertRaises(RuntimeError):
            selector.start()
        with self.assertRaises(ValueError):
            selector.complete([.1,np.nan,0],[0]*3,[1]*3)
        selector.complete([.2]*3,[0]*3,[0]*3)
        with self.assertRaises(RuntimeError):
            selector.complete([.2]*3,[0]*3,[0]*3)
