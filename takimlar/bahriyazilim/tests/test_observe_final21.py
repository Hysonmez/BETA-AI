"""Generated boundary cases for ticket semantics. No hardware results here."""
import unittest
import numpy as np
from src.upgrade21 import Delivery
from training.observe_final21 import observe,summary

class Tickets(unittest.TestCase):
    @staticmethod
    def scenario(rate,lost=None):
        now=[0]
        def data():
            rng=np.random.default_rng(21)
            for i in range(1500):
                t=i/100
                now[0]=int(i)*10_000_000+100_000
                noise=rng.normal(0,.004,6)
                x=np.array([0.,0.,-9.80665,0.,rate if i>=200 else 0.,0.])+noise
                yield t,x,.1,now[0]-100_000,int(i==lost)
        app=Delivery(cautious=True,clock_ns=lambda:now[0])
        return list(observe(data(),app))

    def test_no_ticket_after_abstention(self):
        items=self.scenario(10)
        info=summary(items)
        self.assertGreater(info['selected'],0)
        self.assertGreater(info['settled'],0)
        self.assertEqual(info['approved'],0)
        self.assertEqual(info['verified'],0)

    def test_completed_ticket(self):
        info=summary(self.scenario(.2))
        self.assertGreater(info['approved'],0)
        self.assertEqual(info['verified'],info['delivered'])
        self.assertEqual(info['invalid_delivered'],0)

    def test_gap_requires_new_origin(self):
        rows=self.scenario(.2,lost=500)
        self.assertEqual(sum(r['event']=='reset' for r in rows),1)
        self.assertEqual(sum(r['event']=='calibration' for r in rows),2)
        self.assertFalse(any(r['event']=='block' for r in rows if 5.0<=r['t']<=7.0))
