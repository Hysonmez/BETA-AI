"""Paired inference must be explicitly selected, causal and reference-only."""
from io import BytesIO
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'training')]
from algila import CNN
from cift import PairNet
from cift_girdi import channels, pair
from cift_kiyas import predict
from saha import load, metrics
from server import Handler, SMALL


class PairTests(unittest.TestCase):
    def test_separate_network(self):
        a=PairNet('cpu')
        self.assertNotEqual(a.path,CNN('cpu').path)
        with self.assertRaises(ValueError):
            a.measure(np.zeros((192,160,3),np.uint8), 15)

    def test_tensor(self):
        empty=np.full((192,160),120,np.float32)
        wet=empty.copy()
        wet[80:]+=24
        x=pair(channels(empty),wet)
        self.assertEqual(x.shape,(1,6,192,10))
        self.assertEqual(x.dtype,np.float32)
        self.assertTrue(np.all(x[0,2,:80]==0))
        self.assertTrue(np.all(x[0,2,80:]==1))
        self.assertTrue(np.all(pair(channels(wet),empty)[0,2,80:]==-1))

    def test_local_peak_only(self):
        net=PairNet('cpu')
        v=np.zeros(192)
        v[34]=1.
        self.assertEqual(net.fuse(100.,v,8,{}),100.)
        v[96]=.9
        self.assertLess(net.fuse(100.,v,8,{}),net.fuse(100.,v,30,{}))
        self.assertGreater(net.fuse(100.,v,8,{}),96.)

    def test_not_a_dry_alarm(self):
        x=np.full((45,192,160,3),155,np.uint8)
        net=PairNet('cpu')
        # Even confident hallucinations must not turn a flat frame into water.
        def artifact(_):
            net.calls+=1
            z=np.full((1,1,192,10),-6.)
            z[:,:,142]=9
            return z
        net.infer=artifact
        rows=predict((x,np.arange(45)/5,15,12),net,'bos')
        self.assertTrue(all(r['cm'] is None for r in rows))
        self.assertEqual(net.calls,35)

    def test_causal_replay(self):
        folder=ROOT/'test-seti/gercek'
        clip=load(folder/'a3k.npz')
        net=PairNet('cpu')
        rows=predict(clip,net,'hizli')
        self.assertEqual(net.calls,349)
        short=(clip[0][:180],clip[1][:180],15.,12.)
        self.assertEqual(predict(short,net,'hizli'),rows[:170])
        m=metrics(rows,json.loads((folder/'cetvel.json').read_text()),15.)
        self.assertGreaterEqual(m['isabet_05cm'],40)
        self.assertEqual(m['duraklamada_uyari'],0)
        self.assertLess(m['ilk_on_uyari_sn'],49)
        self.assertLess(abs(m['ilk_esik_sn']-50),2)

    def test_panel_isolation(self):
        app=SimpleNamespace(host='127.0.0.1:1234',streams={},detector=CNN('cpu'),
                            verbose=False,lock=threading.Lock())
        def send(i,paired,phase,method):
            h=Handler.__new__(Handler)
            h.path='/frame'
            h.server=app
            cfg=dict(t=i/5,span=15,limit=12,ref=phase,method=method,id=5,
                     source='file',paired=paired)
            h.headers={'Origin':'http://'+app.host,'Host':app.host,
                       'Content-Length':str(SMALL),'X-Aqua':json.dumps(cfg)}
            h.rfile=BytesIO(bytes([150])*SMALL)
            h.reply=lambda code,r:(code,r)
            return h.process_frame()
        self.assertEqual(send(0,True,'off','v42')[0],400)
        self.assertEqual(send(0,'false','start','v5')[0],400)
        for i in range(10):
            self.assertEqual(send(i,True,'collect' if i else 'start','v5')[0],200)
        self.assertEqual(send(10,False,'active','v5')[0],409)
        code,row=send(10,True,'active','v5')
        self.assertEqual((code,row['paired'],row['pair_calls']),(200,True,1))
        self.assertEqual(app.detector.calls,0)
