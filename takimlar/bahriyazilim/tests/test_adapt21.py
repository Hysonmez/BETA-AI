"""Synthetic tests for time ordering, bounded influence, and exact branch isolation."""
import unittest
import numpy as np
from src.adapt21 import Memory,Probe,MEMORY,MIN_SUPPORT
from src.upgrade21 import Team,Delivery
from training.continuous110 import continuous
from training.replay20 import trial

def step(m,measure=1.2,pred=1.,prob=.7,slots=1,rough=False,delay=.1):
    frozen=tuple(m.snapshot(i) for i in (False,True))
    probes=[Probe(j,rough,5. if rough else 1.,pred,prob,pred,prob,1.2,0) for j in range(slots)]
    m.settle(probes,[measure]*slots,[delay]*slots,frozen)

class Calibration(unittest.TestCase):
    def setUp(self):
        self.m=Memory(.10275)

    def test_warmup(self):
        for _ in range(MIN_SUPPORT-1):step(self.m)
        s=self.m.snapshot(False)
        self.assertEqual((s.bias,s.shift,s.typical),(0,0,0))

    def test_no_duplicate_credit(self):
        for _ in range(20):step(self.m,slots=9)
        self.assertEqual(len(self.m.history[0]),20)
        self.assertEqual(len(self.m.history[1]),0)
        self.assertGreater(self.m.snapshot(False).bias,0.)
        self.assertGreater(self.m.snapshot(False).shift,0.)
        self.assertEqual(self.m.snapshot(False,False).bias,0.)

    def test_regime_isolated_and_motion_margin(self):
        for _ in range(23):step(self.m,rough=True)
        a,b=self.m.snapshot(False),self.m.snapshot(True)
        self.assertEqual(a.n,0)
        self.assertEqual(b.n,23)
        self.assertGreater(b.apply(1.,.8,12.)[1],b.apply(1.,.8,5.)[1])

    def test_expiry(self):
        for _ in range(MEMORY+20):step(self.m)
        self.assertEqual(len(self.m.history[0]),MEMORY)
        for _ in range(MEMORY):step(self.m,rough=True)
        self.assertFalse(self.m.history[0])

    def test_no_late_data(self):
        step(self.m,delay=.91)
        self.assertEqual(self.m.snapshot(False).n,0)

    def test_caution_and_clipping(self):
        for _ in range(20):step(self.m,measure=500.,prob=.99)
        s=self.m.snapshot(False)
        self.assertTrue(s.caution)
        self.assertLessEqual(s.bias,.12)
        self.assertGreaterEqual(s.shift,-.14)
        self.assertLessEqual(s.spread,.48)

    def test_shadow_stops_bad_correction(self):
        for _ in range(18):
            step(self.m,measure=1.2)
            step(self.m,measure=.70)
        self.assertEqual(self.m.snapshot(False).bias,0.)

    def test_reset_drops_state(self):
        app=Delivery()
        for _ in range(20):step(app.team.memory)
        self.assertGreater(app.calibration()['mild']['n'],0)
        app.change_vessel()
        self.assertEqual(app.calibration(),Delivery().calibration())

    def test_duplicate_feedback_fails_closed(self):
        team=Team()
        _,_,_,x=next(continuous())
        h=x[:280]
        g=h[:,:3].astype('d').reshape(28,10,3).mean(1).astype('f')
        trial(team,g,None,h)
        self.assertEqual(team.memory.count,0)
        values=np.ones(len(team.decisions))
        slots=[q['slot'] for q in team.decisions]
        duplicate=next(i for i,v in enumerate(slots) if slots.count(v)>1)
        values[duplicate]=2.
        with self.assertRaises(ValueError):team.finish(values,np.zeros_like(values))
        self.assertFalse(team.active)
        self.assertEqual(team.memory.count,0)

    def test_old_profile_stats_do_not_escape(self):
        app=Delivery()
        report=app.calibration()
        report['rough']['n']=1000
        self.assertEqual(app.calibration()['rough']['n'],0)

if __name__=='__main__':unittest.main()
