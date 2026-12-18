import sys
import unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from aqua import Detector
from optik import select_line
from girdi import tensor
from algila import CNN


class OpticalRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net=Detector('cpu')

    def test_dark_mark_different_locations(self):
        for h in (18,54,120,166):
            for width in (1,2,3):
                a=np.full((192,160,3),195,np.uint8)
                a[h:h+width]-=28
                self.assertIsNone(self.net.measure(a,16)[0])

    def test_glare_and_second_line(self):
        y=np.arange(192)[:,None]
        for h in (44,90,145):
            a=np.full((192,160,3),180.,np.float32)
            a[h:]-=[41,28,17]
            a+=39*np.exp(-.5*((y-h+1)/1.5)**2)[:,:,None]
            a[16:18]-=26
            v=self.net.measure(a.astype('uint8'),16)[0]
            self.assertAlmostEqual(v,16-h/12,delta=.5)

    def test_roi_unchanged_one_inference(self):
        im=np.random.default_rng(525).integers(0,256,(192,160,3),dtype='uint8')
        original=im.copy()
        before=self.net.calls
        self.net.measure(im,16)
        self.assertEqual(self.net.calls-before,1)
        np.testing.assert_array_equal(im,original)

    def test_standard_cases(self):
        for key in ('golge','yansima'):
            with np.load(ROOT/'test-seti/ek'/(key+'.npz'),allow_pickle=False) as data:
                for img,ref in zip(data['rgb'],data['ref_cm']):
                    cm=self.net.measure(img,16)[0]
                    if key=='golge':
                        self.assertIsNone(cm)
                    else:
                        self.assertAlmostEqual(cm,ref,delta=.5)

    def test_raw_profile_preserved(self):
        a=np.random.default_rng(5).integers(0,256,(192,160,3),dtype='uint8')
        s=a.transpose(2,0,1).astype('float32').reshape(3,192,10,16).mean(-1)
        r=np.arange(192)
        ref=np.concatenate([(s[:,np.maximum(0,r-1)]-s)/24,
            (s[:,np.maximum(0,r-3)]-s[:,np.minimum(191,r+2)])/40])
        np.testing.assert_allclose(tensor(a)[0],ref.clip(-2,2),atol=1e-6)

    def test_invalid_peak_rejected(self):
        with self.assertRaises(ValueError):
            select_line(np.full((192,10),np.nan),np.ones((192,10),bool))


from dogrulama import BoundaryTracker


class Confirmation(unittest.TestCase):
    def test_glint_is_not_an_alarm(self):
        t=BoundaryTracker(12)
        for time,value in [(0,11.6),(.2,12.4),(.4,None),(.6,10.4)]:
            self.assertNotEqual(t.update(time,value,.98)['state'],'limit')

    def test_initial_high_and_loss(self):
        t=BoundaryTracker(12)
        self.assertIsNone(t.update(0,13,.97)['cm'])
        self.assertIsNone(t.update(.2,13,.97)['cm'])
        self.assertEqual(t.update(.4,13,.97)['state'],'limit')
        for i in range(3,12):
            self.assertEqual(t.update(.2*i,None)['state'],'unseen')
        self.assertNotEqual(t.update(2.4,7,.99)['state'],'limit')

    def test_weak_then_consistent(self):
        t=BoundaryTracker(12)
        for s in (0,.2,.9,1.1):
            self.assertIsNone(t.update(s,7,.66)['cm'])
        self.assertEqual(t.update(1.3,7,.66)['cm'],7)

    def test_rising_crossing(self):
        t=BoundaryTracker(12)
        states=[t.update(i/5,11+i*.3,.99)['state'] for i in range(7)]
        self.assertEqual(states[5],'limit')

    def test_http_uses_guard_in_standard_mode(self):
        import json
        from io import BytesIO
        import threading
        from types import SimpleNamespace
        from server import Handler,SMALL
        model=Detector('cpu')
        app=SimpleNamespace(host='127.0.0.1:1234', streams={},detector=model,
                            verbose=False,lock=threading.Lock())
        rgb=np.full((192,160,3),180,np.uint8)
        rgb[30:]=[82,122,148]
        states=[]
        for i in range(3):
            h=Handler.__new__(Handler)
            h.path='/frame'
            h.server=app
            cfg=dict(t=i/5,span=16,limit=12,ref='off',id=3,source='file')
            h.headers={'Origin':'http://'+app.host,'Host':app.host,
                       'Content-Length':str(SMALL),'X-Aqua':json.dumps(cfg)}
            h.rfile=BytesIO(rgb.tobytes())
            h.reply=lambda status,result:(status,result)
            status,r=h.process_frame()
            self.assertEqual(status,200)
            states.append(r['state'])
        self.assertEqual(states,['unseen','unseen','limit'])
