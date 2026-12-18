import json
import sys
import threading
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'training')]
from algila import CNN
from referans import EmptyReference, ReferenceError
from referans_kiyas import development, scenes, compare
from server import Handler, SMALL
from panel_kiyas import compare as replay


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        self.model = CNN('cpu')
        self.frame = np.full((192,160,3), 192, np.uint8)
        self.frame[40:42] -= 32
        self.app = SimpleNamespace(host='127.0.0.1:1234', streams={}, detector=self.model,
                                   verbose=False, lock=threading.Lock())

    def send(self, i, phase, frame=None, key=1, source='file'):
        h = Handler.__new__(Handler)
        h.path = '/frame'
        h.server = self.app
        cfg = dict(t=i/5, span=16, limit=12, ref=phase, id=key, source=source)
        h.headers = {'Origin':'http://'+self.app.host, 'Host':self.app.host,
                     'Content-Length':str(SMALL), 'X-Aqua':json.dumps(cfg)}
        h.rfile = BytesIO((self.frame if frame is None else frame).tobytes())
        h.reply = lambda status, result: (status,result)
        return h.process_frame()

    def calibrate(self):
        for i in range(10):
            code,r = self.send(i, 'collect' if i else 'start')
            self.assertEqual((code,r['calibration'],r['cm'],r['cnn_ms']),(200,i+1,None,None))
        self.assertEqual(r['ref'],'active')
        self.assertEqual(self.model.calls,0)

    def test_session_and_baseline(self):
        self.calibrate()
        self.assertEqual(self.send(10,'active')[1]['cm'],None)
        self.assertEqual(self.model.calls,1)
        self.assertEqual(self.send(10,'active',key=2)[0],409)
        self.assertEqual(self.send(10,'off',key=2)[1]['cm'],round(self.model.measure(self.frame,16)[0],3))
        self.assertEqual(self.send(11,'off')[0],409)
        self.assertEqual(self.send(12,'start')[0],409)
        self.assertEqual(self.send(13,'collect')[0],409)
        self.assertEqual(self.send(14,'start',source='sample')[0],400)
        self.assertEqual(self.send(40,'active')[0],409)
        self.app.streams.clear()
        self.assertEqual(self.send(41,'active')[0],409)

    def test_no_relearning(self):
        self.calibrate()
        wet = self.frame.copy()
        wet[96:] -= np.array([47,24,10], np.uint8)
        for i in range(10,42):
            code,r = self.send(i,'active',wet)
            self.assertEqual(code,200)
            self.assertAlmostEqual(r['cm'],8,delta=.2)
        self.assertIsNone(self.send(42,'active')[1]['cm'])

    def test_invalid_capture(self):
        for level in (0,255):
            self.assertEqual(self.send(0,'start',np.full_like(self.frame,level))[0],409)
        ref = EmptyReference()
        ref.add(self.frame,0)
        with self.assertRaises(ReferenceError): ref.add(self.frame,1)
        for bad in (self.frame-20, np.roll(self.frame,15,axis=0)):
            ref = EmptyReference()
            for i in range(9): ref.add(self.frame,i/5)
            with self.assertRaises(ReferenceError): ref.add(bad,1.8)
            self.assertFalse(ref.ready)
        self.assertEqual(self.send(0,'start',source='camera')[0],200)
        self.assertEqual(self.send(1,'collect',np.zeros_like(self.frame),source='camera')[0],409)
        self.assertEqual(self.send(2,'collect',source='camera')[0],409)

    def test_labels_are_not_features(self):
        clip = next(clip for name,clip in scenes() if name=='iz_dolum')
        r = compare(self.model,clip)
        self.assertEqual(self.model.calls,90)
        self.assertGreater(r['kapali']['yanlis_okuma'],0)
        self.assertEqual(r['acik']['yanlis_okuma'],0)
        self.assertGreaterEqual(r['acik']['isabet'],76)
        self.assertEqual(r['acik']['olay']['erken_uyari'],1)
        clip[2][20:] = 1.
        self.assertEqual(compare(self.model,clip)['acik']['olay']['uyari_olayi'],
                         r['acik']['olay']['uyari_olayi'])

    def test_development_only_and_replay(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'dev.npz'
            labels = np.full(15,np.nan)
            for part, n in [('test',15),('gelistirme',9),('gelistirme',15)]:
                np.savez(p,bolum=part,span=16,limit=12,ref_cm=labels,su_yok=np.arange(15)<n,
                         t=np.arange(15)/5,rgb=np.stack([self.frame]*15))
                if part=='test' or n<10:
                    with self.assertRaises(ValueError): development(p)
            self.assertEqual(len(development(p)[0]),15)
            self.app.record = tmp
            self.calibrate()
            for i in range(10,15): self.send(i,'active')
            rec, = Path(tmp).glob('file-*')
            r = replay(rec,p)
            self.assertEqual((r['eslesen'],r['varlik_uyumu'],r['bos_referans']),(5,1,True))
