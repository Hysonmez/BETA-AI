from pathlib import Path
import unittest
import sys
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'training')]
from iklim7.uyarlama import nem_egilimi
from oturum72 import evaluate
from ida import Climate


class Checks(unittest.TestCase):
    def test_bounds(self):
        for center,step,limit in [(100,.1,100),(0,-.1,0)]:
            self.assertEqual(nem_egilimi([(20,center+(i-24)*step) for i in range(25)],50),(limit,True))

    def test_short_and_reversal(self):
        for v in (list(range(24)),[50]*10+[51]*10+[49]*5,[50]*25):
            self.assertEqual(nem_egilimi([(20,h) for h in v],49.1),(49.1,False))

    def test_timing(self):
        m=Climate()
        rows=[m.add((20,40+i*.02),'sim') for i in range(70)]
        self.assertEqual(rows[38]['mae72'],None)
        self.assertTrue(rows[39]['mae72'])
        self.assertTrue(rows[24]['humidity_trend'])
        self.assertEqual(rows[24]['pred72'][1],40.88)
        self.assertEqual(evaluate(rows)['hedef'],31)
        self.assertAlmostEqual(evaluate(rows)['mae']['v72'][1],rows[-1]['mae72'][1],delta=.00011)
