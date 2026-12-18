import unittest
import math
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from aqua import Detector, Tracker


class Level(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=Detector()

    def test_known_heights(self):
        for height in (2,5,8,12,14):
            img=np.full((288,320,3),224,dtype=np.uint8)
            img[288-18*height:,:]=[82,156,178]
            cm,_,_=self.d.measure(img,16)
            self.assertAlmostEqual(cm,height,delta=.12)

    def test_no_line(self):
        for v in (0,120,255):
            self.assertIsNone(self.d.measure(np.full((160,160,3),v,np.uint8),16)[0])

    def test_conflicting_lines(self):
        img=np.full((288,320,3),234,dtype=np.uint8)
        img[78:]=[161,186,195]
        img[210:]=[75,132,160]
        self.assertIsNone(self.d.measure(img,16)[0])

    def test_geometry(self):
        with self.assertRaises(ValueError):
            self.d.measure(np.zeros((40,200,3)),16)
        with self.assertRaises(ValueError):
            self.d.measure(np.zeros((80,200,3)),0)


class Trend(unittest.TestCase):
    def simulate(self,f):
        tracker=Tracker(12)
        return [tracker.update(i/5,f(i/5)) for i in range(41)]

    def test_up(self):
        r=self.simulate(lambda t:3+t*.5)
        self.assertIsNone(r[12]['eta'])
        self.assertAlmostEqual(r[-1]['speed'],.5)
        self.assertAlmostEqual(r[-1]['eta'],10,delta=.4)
        self.assertEqual(r[-1]['state'],'near')

    def test_steady_falling_and_slosh(self):
        for f in (lambda t:3,lambda t:10-.5*t,lambda t:5+math.sin(4*t)):
            self.assertFalse(any(r['eta'] is not None for r in self.simulate(f)))

    def test_obscured(self):
        tracker=Tracker(12)
        for i in range(26):
            tracker.update(i/5,3+i/10)
        self.assertEqual(tracker.update(5.2,None)['state'],'unseen')
        self.assertIsNone(tracker.update(5.4,6)['eta'])

    def test_interrupted(self):
        tracker=Tracker(12)
        for i in range(26):
            tracker.update(i/5,3+i/10)
        self.assertIsNone(tracker.update(10,8)['speed'])
        self.assertIsNone(tracker.update(0,3)['speed'])

    def test_stopped_pouring(self):
        self.assertIsNone(self.simulate(lambda t:2+min(t,6))[-1]['eta'])

    def test_limit(self):
        r=self.simulate(lambda t:6+t)[-1]
        self.assertEqual(r['state'],'limit')
        self.assertEqual(r['eta'],0)


if __name__=='__main__':
    unittest.main()
