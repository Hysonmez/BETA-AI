import sys
import math
import unittest
from pathlib import Path
import numpy as np
from io import BytesIO
from types import SimpleNamespace
import threading
import json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.append(str(ROOT/'training'))
from aqua import Detector,Tracker
from algila import locate
from olay import events
from server import Handler, SMALL
from saglik import Camera
from kayit import labels,mapping


class Optics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=Detector('cpu')

    def test_shadow(self):
        for i in range(61):
            a=np.full((192,160,3),224,np.uint8)
            a[round(192-(3+i*.1)*12):]-=25
            self.assertIsNone(self.d.measure(a,16)[0])

    def test_clear_tilt(self):
        for angle in [-8,-5,0,5,8]:
            a=np.full((288,320,3),220,np.uint8)
            y=np.arange(288)[:,None]-180-(np.arange(320)[None,:]-160)*math.tan(math.radians(angle))
            a[y>=0]-=10
            a[abs(y)<=1.5]-=32
            self.assertAlmostEqual(self.d.measure(a,16)[0],6,delta=.30)

    def test_cover(self):
        a=np.full((192,160,3),210,np.uint8)
        a[120:,:]=[70,160,190]
        a[:,48:96]=150
        self.assertAlmostEqual(self.d.measure(a,16)[0],6,delta=.30)

    def test_bad_logits(self):
        with self.assertRaises(ValueError):locate(np.full((192,10),np.nan))

    def test_camera(self):
        c=Camera()
        a=np.full((192,160,3),150,np.uint8)
        self.assertFalse(c.check(a,0))
        self.assertTrue(c.check(a,3))
        self.assertFalse(c.check(a+1,3.2))
        self.assertTrue(c.check(a*0,3.4))
        self.assertTrue(c.check(a+104,3.6))


class Signal(unittest.TestCase):
    def test_slow(self):
        for v in [.005,.01,.02,.03]:
            t=Tracker(12)
            r=[t.update(i/5,4+v*i/5) for i in range(300)]
            self.assertAlmostEqual(r[-1]['speed'],v,places=4)
            self.assertGreater(r[-1]['eta'],120)

    def test_noise(self):
        t=Tracker(12)
        rng=np.random.default_rng(42)
        for i in range(3000):
            self.assertIsNone(t.update(i/5,4+rng.normal(0,.15))['eta'])

    def test_swell(self):
        for period in [3,6,10]:
            t=Tracker(12)
            for i in range(301):
                self.assertIsNone(t.update(i/5,6+math.sin(i/5*2*math.pi/period))['eta'])

    def test_lost(self):
        t=Tracker(12)
        readings=[t.update(i/5,3+.3*i/5 if i%10 else None) for i in range(126)]
        self.assertTrue(all(r['cm'] is None for r in readings[::10]))
        self.assertGreaterEqual(sum(r['eta'] is not None for r in readings[31:]),.9*95)

    def test_glitch(self):
        t=Tracker(12)
        t.update(0,3)
        self.assertIsNone(t.update(.2,14)['cm'])
        self.assertEqual(t.update(.4,3)['cm'],3)

    def test_lock(self):
        t=Tracker(12)
        t.update(0,12.1)
        self.assertEqual(t.update(.6,11.9)['state'],'limit')
        for i in range(1,22):r=t.update(.6+i/5,11.5)
        self.assertNotEqual(r['state'],'limit')

    def test_events(self):
        r=[dict(t=i,referans_cm=7+i,state='near' if i>=2 else 'steady',eta=5-i) for i in range(7)]
        d=events(r,12)
        self.assertEqual(d['on_sure_sn'],[3])
        self.assertEqual(d['eta_5_mae'],0.)
        self.assertEqual(d['uyari_olayi'],1)

    def test_false_event(self):
        rows=[dict(t=i,referans_cm=3,state='near' if i<5 else 'steady',eta=None) for i in range(18)]
        self.assertEqual(events(rows,12)['yanlis'],1)
        self.assertEqual(events(rows[:8],12)['acik'],1)

    def test_project(self):
        y,x=mapping([[0,0],[1,0],[1,1],[0,1]],160,192)
        np.testing.assert_array_equal(y,np.indices((192,160))[0])
        np.testing.assert_array_equal(x,np.indices((192,160))[1])
        np.testing.assert_allclose(labels([[0,3],[2,4]],np.arange(11)/5,16),3+np.arange(11)/10)


class API(unittest.TestCase):
    def request(self,origin='http://127.0.0.1:1234',size=SMALL):
        h=Handler.__new__(Handler)
        h.path='/frame'
        h.headers={'Origin':origin,'Host':'127.0.0.1:1234','Content-Length':str(size),
                   'X-Aqua':json.dumps(dict(t=0,id=10,span=16,limit=12,source='camera'))}
        h.server=SimpleNamespace(host='127.0.0.1:1234',streams={},detector=Detector('cpu'),
                                 verbose=False,lock=threading.Lock())
        h.rfile=BytesIO(bytes(SMALL))
        h.reply=lambda c,p:(c,p)
        return h.process_frame()
    def test_origin(self):self.assertEqual(self.request('http://invalid')[0],403)
    def test_size(self):self.assertEqual(self.request(size=12)[0],400)
    def test_dark(self):self.assertEqual(self.request()[1]['state'],'unseen')
