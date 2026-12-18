import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
sys.path.append(str(root/'training'))
from olay import events
from takip import Tracker
from algila import CNN
from aqua import Detector
from prova import run
from kayit import convert
from yonet import select


def crossing(at,start,kind='near'):
    rows=[dict(t=i,referans_cm=11 if i<at else 12.1,
               state=kind if i>=start else 'rising',eta=None) for i in range(at+6)]
    return events(rows,12)

class Episodes(unittest.TestCase):
    def test_16s(self):
        r=crossing(16,0)
        self.assertEqual((r['on_sure_sn'],r['yanlis'],r['kacan']),([16],0,0))

    def test_late(self):
        for start,kind in [(9,'near'),(10,'limit'),(11,'limit')]:
            r=crossing(10,start,kind)
            self.assertEqual((r['erken_uyari'],r['gec_uyari'],r['kacan']),(0,1,1))

    def test_bounds(self):
        for t in (2,180):self.assertEqual(crossing(t,0)['erken_uyari'],1)
        self.assertEqual(crossing(181,0)['erken_uyari'],0)

    def test_merge(self):
        rows=[dict(t=i,state=s,referans_cm=10,eta=None)
              for i,s in enumerate(['near','rising','near'])]
        self.assertEqual(events(rows,12)['uyari_olayi'],1)

    def test_no_reuse(self):
        rows=[dict(t=i,state='near',referans_cm=12 if i in (5,10) else 10,eta=None)
              for i in range(15)]
        r=events(rows,12)
        self.assertEqual((r['erken_uyari'],r['uyarisiz']),(1,1))

    def test_no_stale_countdown(self):
        tr=Tracker(12)
        for i in range(41):r=tr.update(i/5,3+i/10)
        self.assertEqual(r['state'],'near')
        for i in range(41,51):r=tr.update(i/5,7)
        self.assertEqual(r['state'],'near')
        self.assertIsNone(r['eta'])
        for i in range(51,81):r=tr.update(i/5,7)
        self.assertFalse(tr.near)
        self.assertEqual(r['state'],'steady')

    def test_missing_clears(self):
        tr=Tracker(12)
        for i in range(41):tr.update(i/5,3+i/10)
        r=tr.update(8.2,None)
        self.assertEqual((r['state'],r['eta'],tr.near),('unseen',None,False))


class Data(unittest.TestCase):
    def test_cross_split(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            (p/'egitim').mkdir()
            np.savez(p/'egitim/a.npz',oturum='kap-1',bolum='egitim',video_sha256='old')
            m=p/'meta.json'
            m.write_text(json.dumps(dict(oturum='kap-1',bolum='test',klip='b',ust_cm=16,esik_cm=12)))
            with self.assertRaisesRegex(ValueError,'Aynı oturum'):convert(m,m,p)

    def test_session_required(self):
        with TemporaryDirectory() as d:
            m=Path(d)/'meta.json'
            m.write_text('{}')
            with self.assertRaisesRegex(ValueError,'oturum'):convert(m,m,m.parent)

    def test_train_excluded(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            np.savez(p/'train.npz',bolum='egitim')
            with self.assertRaisesRegex(ValueError,'test kayıtları'):run(p,p/'out','cpu')

    def test_split_scores(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            (p/'yapay').mkdir()
            rgb=np.full((1,192,160,3),224,np.uint8)
            rgb[:,96:]=[80,140,180]
            common=dict(rgb=rgb,t=[0.],span=16,limit=12)
            np.savez(p/'a.npz',**common,bolum='test',oturum='ornek',video_sha256='x',ref_cm=[4])
            np.savez(p/'yapay/b.npz',**common,ref_cm=[8])
            r=run(p,p/'out','cpu')
            self.assertEqual((r['ornek_sayisi'],r['metrik_degeri']),(1,0))
            self.assertEqual(json.loads((p/'out/yapay/sonuc.json').read_text())['metrik_degeri'],1)

    def test_auto(self):
        with patch('yonet.ort.get_available_providers',return_value=[]):
            self.assertEqual(select('auto')[0],'cpu')
        with patch('yonet.ort.get_available_providers',return_value=['TIDLExecutionProvider']), \
             patch('yonet.platform.machine',return_value='aarch64'),patch('yonet.platform.system',return_value='Linux'):
            self.assertEqual(select('auto')[0],'tidl8')


class KnownLimitations(unittest.TestCase):
    def rim(self,step):
        a=np.full((288,320,3),220,np.uint8)
        a[180:]-=step
        a[179:182]-=30
        v=Detector('cpu').measure(a,16)[0]
        self.assertIsNone(v)

    def test_k1b(self):self.rim(25)

    def test_k1c(self):self.rim(0)

    def lead(self,signal,at):
        tracker=Tracker(12)
        warnings=[i/5 for i in range(at*5) if tracker.update(i/5,signal(i/5))['state']=='near']
        self.assertTrue(warnings and at-warnings[0]>=5)

    @unittest.expectedFailure
    def test_t1(self):self.lead(lambda t:3+.3*t+.4*math.sin(2*math.pi*t/1.2),30)

    @unittest.expectedFailure
    def test_t5(self):self.lead(lambda t:3+t//10+min(t%10,2)/2,82)
