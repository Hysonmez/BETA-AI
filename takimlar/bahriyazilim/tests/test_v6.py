import json
from pathlib import Path
import sys
import unittest
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'training')]
from dalga import Motion,profile
from ongoru import forecast
from pompa import Pump
from saglik import Camera
from panel6 import explain
from ida_kopru import payload
from v6_sina import faults


class Tests(unittest.TestCase):
    def test_health(self):
        r=faults()
        self.assertEqual(r['normal_hata'],0)
        self.assertEqual(r['donma'][0],2.)
        for k in ('odak','kayma','karanlik','parlama'):
            self.assertLessEqual(r[k][0],1.)

    def test_camera_recovers(self):
        cam=Camera()
        a=np.random.default_rng(33).integers(50,140,(192,160,3),dtype=np.uint8)
        cam.check(a,0)
        for i in range(1,8):
            result=cam.check(np.full_like(a,100),i/5)
        self.assertTrue(result)
        self.assertFalse(cam.check(a,2))

    def test_virtual_only(self):
        sim=Pump()
        def step(t,cm,state='limit'):
            return sim.update(dict(t=t,cm=cm,state=state),12)
        self.assertEqual(step(0,11,'near')['durum'],'beklemede')
        self.assertEqual(step(.2,12.2)['durum'],'çalışıyor')
        self.assertAlmostEqual(step(.5,11.9)['litre'],.02)
        self.assertEqual(step(.7,None,'unseen')['durum'],'askıda')
        self.assertEqual(step(.9,11.9)['durum'],'beklemede')
        self.assertEqual(step(1.1,12.2)['durum'],'çalışıyor')
        self.assertEqual(step(5,12.5)['durum'],'askıda')
        self.assertEqual(step(5.2,10.)['durum'],'beklemede')

    def test_evidence(self):
        z=np.full((192,10),-5.)
        z[30]=6
        masked=z.copy()
        masked[30,1]=-1000
        result=explain(z,masked,30.)
        self.assertEqual(sum(result['maske']),1)
        self.assertLess(result['oylar'][1],.1)
        self.assertGreater(result['oylar'][2],.9)

    def test_geometry(self):
        y,x=np.indices((192,160))
        a=np.repeat((80+60*(y>=88+.1*x))[:,:,None],3,axis=2).astype('uint8')
        p=profile(a,16,8)
        self.assertTrue(p['available'])
        self.assertLess(p['angle'],-4)
        self.assertAlmostEqual(p['center'],8,delta=.15)
        self.assertFalse(profile(a*0,16,8)['available'])
        self.assertIsNone(profile(a,16,None))

    def test_no_stale_roll(self):
        m=Motion()
        for i in range(40):
            result=m.update(i/5,dict(available=True,center=7.,delta=np.sin(i*.8)))
        self.assertEqual(result,'yalpa')
        self.assertEqual(m.update(8,None),'belirsiz')
        self.assertEqual(m.update(10,dict(available=True,center=7,delta=0)),'izleniyor')

    def test_forecast(self):
        q=[(i/5,8+.04*i) for i in range(51)]
        self.assertIsNone(forecast(q[:-1],9.8,12))
        self.assertIsNone(forecast(q,11,12))
        self.assertIsNone(forecast(q[:6]+q[7:]+[(10.2,10.1)],10.2,12))
        a=forecast(q,10.,12)
        self.assertTrue(0<=a['sure_sn']<=30)
        self.assertTrue(0<=a['gecis_puani']<=1)
        self.assertIsNone(forecast([(i/5,9.) for i in range(51)],10.,12))

    def test_vehicle_output(self):
        message=dict(schema='aqua/1',valid=False,source='file',latched=True,
                     state='limit',level_cm=13.,sim_pump='on',image='secret')
        r=json.loads(payload(json.dumps(message)))
        self.assertNotIn('image',r)
        self.assertNotIn('sim_pump',r)
        self.assertTrue(r['latched'])
        self.assertIsNone(r['level_cm'])
        self.assertFalse(r['above'])
        with self.assertRaises(ValueError):payload('{}')
