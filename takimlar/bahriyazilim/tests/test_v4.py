import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'training')]
from algila import CNN
from esdeger import compare
from holdout import cases
from kayit import labels, convert
from olay import events
from panel_kayit import Recorder
import panel_kiyas
from prova import score,load
from takip import Tracker


class Capture(unittest.TestCase):
    def test_dry_hidden_visible(self):
        ref,dry=labels([[0,'su_yok'],[2,None],[3,1],[5,2]],np.arange(6),16,True)
        np.testing.assert_equal(dry,[True,True,False,False,False,False])
        np.testing.assert_allclose(ref,[np.nan,np.nan,np.nan,1,1.5,2])
        with self.assertRaises(ValueError):labels([[0,'typo'],[2,1]],np.arange(3),16)

    def test_no_dry_credit(self):
        rows=[dict(t=i,state='near',eta=None,su_yok=i<4,
                   referans_cm=None if i<4 else 10 if i<5 else 12) for i in range(7)]
        r=events(rows,12)
        self.assertEqual((r['yanlis'],r['erken_uyari'],r['gec_uyari']),(1,0,1))

    def test_no_credit_for_long_silence(self):
        r=events([dict(t=i,state='near' if i<3 or 13<=i<17 else 'steady',
                       referans_cm=11 if i<17 else 12,eta=None) for i in range(22)],12)
        self.assertEqual((r['yanlis'],r['on_sure_sn']),(1,[4]))

    def test_dry_only(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'dry.npz'
            rgb=np.stack([x for k,x,_ in cases() if k=='K1c_cizgi'])
            np.savez(p,rgb=rgb,t=np.arange(50)/5,ref_cm=np.full(50,np.nan),
                     su_yok=np.ones(50,bool),limit=12,span=16)
            # Keep the original 50 false positives as a metric regression check.
            with patch("prova.Detector",CNN), contextlib.redirect_stdout(io.StringIO()):
                result=score([p],Path(tmp)/'out','cpu','yapay')
            m=result['ek_metrikler']
            self.assertEqual((m['susuz_kare'],m['susuz_sahte_olcum'],m['kapali']),(50,50,0))
            self.assertEqual(result['metrik_degeri'],0)
            self.assertTrue(all(type(x) in (int,float) for x in m.values()))

            with contextlib.redirect_stdout(io.StringIO()):
                result=score([p],Path(tmp)/'out','cpu','yapay')
            m=result['ek_metrikler']
            self.assertEqual((m['susuz_kare'],m['susuz_sahte_olcum'],m['kapali']),(50,0,0))
            self.assertEqual(result['metrik_degeri'],1)
            self.assertTrue(all(type(x) in (int,float) for x in m.values()))

    def test_invalid_dry_mask(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'invalid.npz'
            np.savez(p,rgb=np.zeros((1,192,160,3),np.uint8),t=[0],ref_cm=[4],
                     su_yok=[True],limit=12,span=16)
            with self.assertRaises(ValueError):load(p)

    def test_offline_metric(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            p=Path(tmp)
            r=score(sorted((ROOT/'test-seti/yapay').glob('*.npz')),p,'cpu','yapay')
            e=r['ek_metrikler']
            self.assertEqual(r['veri_grubu'],'yapay')
            self.assertEqual((e['isabet'],e['erken_uyari'],e['yanlis']),(310,1,0))
            self.assertEqual(json.loads((p/'ortam.json').read_text())['klipler']['dolum']['on_sure_sn'],[3.8])
            self.assertAlmostEqual(e['asama_kapsama_orani'],1,delta=.05)

    def test_engine_family_accuracy(self):
        # Both sessions are CPU, to test the scoring logic without claiming TIDL.
        items=[(k,x,y,y is None,16,.3) for k,x,y in cases() if k in ('K3_los','K1c_cizgi')]
        r=compare(CNN('cpu'),CNN('cpu'),items)
        self.assertEqual(r['aileler']['K3_los']['cpu_isabet'],50)
        self.assertEqual(r['aileler']['K1c_cizgi']['alt_sahte'],50)
        self.assertEqual(r['isabet_farki_puan'],0)

    def test_capture_and_replay(self):
        with TemporaryDirectory() as tmp:
            p=ROOT/'test-seti/yapay/dolum.npz'
            images,times,_,span,limit=load(p)
            rec=Recorder(tmp,'file')
            m=CNN('cpu')
            tracker=Tracker(limit)
            for t,x in zip(times,images):
                r=tracker.update(float(t),*m.measure(x,span))
                rec.append(x,dict(t=float(t),span=span,limit=limit,source='file'),dict(**r,motor='cpu'))
            alarm,=rec.path.glob('alarm-*.npz')
            with np.load(alarm) as d:
                self.assertAlmostEqual(d['t'][-1]-d['t'][0],5)
                self.assertEqual(json.loads(d['sonuc'][-1])['state'],'near')
            res=panel_kiyas.compare(rec.path,p)
            self.assertEqual((res['eslesen'],res['p95_cm'],res['hedef']),(80,0,True))

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg gerekli')
    def test_nonzero_start(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            video=d/'kayma.mp4'
            frames=np.zeros((15,192,160,3),np.uint8)
            frames[6:9]=200
            subprocess.run(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','160x192',
                '-r','15','-i','-','-c:v','mpeg4','-output_ts_offset','1',str(video)],
                input=frames.tobytes(),check=True)
            meta=d/'klip.json'
            meta.write_text(json.dumps(dict(klip='offset',oturum='a',bolum='gelistirme',
                ust_cm=16,esik_cm=12,koseler=[[0,0],[1,0],[1,1],[0,1]],etiket=[[0,'su_yok'],[1,'su_yok']])))
            with self.assertWarnsRegex(UserWarning,'başlangıcı'):
                p=convert(video,meta,d)
            with np.load(p) as f:
                self.assertAlmostEqual(float(f['baslangic_sn']),1)
                self.assertTrue(f['su_yok'].all())
                self.assertAlmostEqual(f['t'][f['rgb'].mean(axis=(1,2,3)).argmax()],.4)


class Pattern(unittest.TestCase):
    def test_diagnostic(self):
        from desen import analyze,shift
        empty=np.random.default_rng(34).integers(60,220,(192,160),dtype=np.uint8)
        frames=np.repeat(empty[None],13,axis=0)
        frames[10,96:]=np.roll(empty[96:],4,axis=1)
        frames[11,96:]=empty[96:]//2
        frames[12,96:]=np.roll(empty[96:],3,axis=1)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'a3.npz'
            np.savez(path,rgb=np.repeat(frames[...,None],3,axis=-1),span=16,bolum='gelistirme',
                     su_yok=[True]*10+[False]*3,ref_cm=[np.nan]*10+[8]*3)
            r=analyze(path)
            self.assertEqual((r['eslesen'],r['medyan_fark_px'],r['iki_px_ve_ustu']),(3,3,2))
        self.assertIsNone(shift(empty,np.zeros_like(empty),80))
