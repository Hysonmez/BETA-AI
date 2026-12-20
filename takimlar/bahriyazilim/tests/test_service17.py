import unittest
import numpy as np
from src.service17 import CheckedCalibration,Delivery
from src.wave17 import Settings,SEEDS
from src.high17 import transform
from training.high17 import accept

class Fake:
    seeds=SEEDS
    def infer(self,g):
        z=np.zeros((1,31))
        z[:,0]=.2
        z[:,21]=.4
        z[:,22:]=-1
        return z

class DeliveryTest(unittest.TestCase):
    def test_missing_consumer(self):
        clock=[0]
        planner=Delivery(clock_ns=lambda:clock[0],net=Fake())
        for i in range(22):
            clock[0]=i*100000000
            decision=planner.push(i,clock[0],[0,0,0],2. if i==21 else 0)
            if i==19:
                cue=decision
                self.assertEqual(cue['decision'],'oner')
        self.assertFalse(planner.take(cue))
        self.assertEqual(planner._core.cal.debt,0.)
        self.assertEqual(len(planner.residuals),1)
    def test_accepted(self):
        clock=[0]
        planner=Delivery(clock_ns=lambda:clock[0],net=Fake())
        for i in range(22):
            clock[0]=i*100000000
            r=planner.push(i,clock[0],[0,0,0],2. if i==21 else 0)
            if i==19:
                self.assertTrue(planner.take(r))
                self.assertFalse(planner.take(r))
        self.assertAlmostEqual(planner._core.cal.debt,.97)
    def test_scale(self):
        c=CheckedCalibration(Settings())
        for a,b,f in ((0,0,False),(-.5,.1,False),(0,np.nan,True),(0,.2,1),(np.inf,1,True)):
            with self.assertRaises(ValueError):c.commit(a,b,f)
            self.assertIsNone(c.pending)
    def test_rough_history(self):
        x=np.zeros((4,80,6))
        self.assertEqual(transform(x)[0].shape,(4,20,28))
        for bad in (x[:,:79],x[:,:,:5],x*float('nan'),x+2200):
            with self.assertRaises(ValueError):transform(bad)
    def test_high_rule(self):
        z=np.array([[1.4,1.5,.9],[1.4,1.51,.93],[1.6,1.7,.95]])
        np.testing.assert_array_equal(accept(z,None),[True,False,False])
        np.testing.assert_array_equal(accept(z,.93),[False,True,False])
