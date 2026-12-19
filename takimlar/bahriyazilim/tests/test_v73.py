import io
import json
import re
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'training')]
from deney73 import Conditional, environment, ranges
from ida import Scenario
from aqua import Detector
from server import Handler
from istatistik73 import score


class Air(unittest.TestCase):
    def test_dew(self):
        self.assertAlmostEqual(environment(20,50)['dew'],9.26,places=2)
        self.assertEqual(environment(25,100)['dew_gap'],0)
        self.assertTrue(environment(25,97)['near_saturation'])
        for t,h in [(70,99),(25,0),(20,101),(-20,.1)]:
            self.assertIsNone(environment(t,h)['dew'])
            self.assertFalse(environment(t,h)['near_saturation'])

    def test_training(self):
        t,h=ranges()['egitim']
        self.assertTrue(environment(t[0],h[1])['in_range'])
        self.assertEqual(environment(t[1],h[0]-.01)['outside_training'],['rh'])

    def test_stats(self):
        rows=[dict(index=i,in_range=True,temp=20,rh=50,pred72=[20,50],
                   pred_adaptive=[21,50]) for i in range(180)]
        self.assertEqual(score(rows[:39])['targets'],0)
        self.assertIsNone(score(rows[:80])['methods']['pred72']['delta_ci95'])
        result=score(rows)
        self.assertEqual(result['targets'],141)
        self.assertEqual(result['methods']['pred72']['ratio'],[None,None])
        self.assertEqual(result['methods']['pred_adaptive']['delta_ci95'][0],[1,1])
        with self.assertRaises(ValueError):
            score(rows[1:])


class Projection(unittest.TestCase):
    def test_expiration_and_recovery(self):
        p=Conditional()
        for i in range(21):
            p.update(i/5,6+min(i,15)/5,12)
        self.assertEqual(p.update(5,None,12,3)['remaining_s'],1)
        self.assertTrue(p.update(6.2,None,12,3)['possible'])
        self.assertIsNone(p.update(13.1,None,12))
        p.update(14,10.,12)
        self.assertIsNone(p.update(14.2,None,12))

    def test_reject(self):
        for rate,start in [(0,9),(-.2,10),(.1,4),(.3,12)]:
            p=Conditional()
            for i in range(15):
                p.update(i/5,start+rate*i/5,12)
            self.assertIsNone(p.update(3,None,12))


class Lab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=Detector('cpu')

    def run_case(self,case,n,capacity=1.):
        s=Scenario(case,'sim',closed=True,capacity=capacity)
        return [s.tick(self.model) for _ in range(n)]

    def test_closed_loop(self):
        slow,fast=[self.run_case('baskin',102,c) for c in (.4,1.6)]
        self.assertGreater(slow[-1]['sim']['peak_cm'],fast[-1]['sim']['peak_cm'])
        self.assertEqual(slow[60]['water']['true_cm'],fast[60]['water']['true_cm'])
        self.assertTrue(any(r['sim']['drain']==1.6 for r in fast))

    def test_blind_pair(self):
        a,b=[self.run_case(case,110) for case in ('donma_baskin','donma_dur')]
        for i in range(60,100):
            for row in (a[i],b[i]):
                self.assertIsNone(row['water']['cm'])
                self.assertEqual(row['sim']['drain'],0)
            self.assertEqual(a[i]['water']['conditional'],b[i]['water']['conditional'])
        self.assertTrue(a[60]['water']['conditional'])
        self.assertTrue(a[-1]['sim']['capped'])
        self.assertEqual(b[-1]['sim']['peak_cm'],8.87)
        self.assertFalse(any(r['sim']['drain'] for r in b))

    def test_sensor(self):
        rows=self.run_case('sensor',176)
        self.assertTrue(all(r['air'] is None and r['risk']['severity'] for r in rows[100:175]))
        self.assertEqual(rows[175]['air']['index'],0)
        self.assertIsNone(rows[175]['air']['pred72'])
        with self.assertRaises(ValueError):
            Scenario('sensor','hdc')

    def test_client_fields(self):
        for script,page in [('ida','ida'),('app','index')]:
            js=(ROOT/'web'/(script+'.js')).read_text()
            html=(ROOT/'web'/(page+'.html')).read_text()
            ids=set(re.findall(r"(?:txt|el|\$)\('([^']+)'",js))
            self.assertFalse(ids-set(re.findall('id="([^"]+)"',html)))

    def test_api(self):
        server=SimpleNamespace(host='test',lock=threading.Lock(),lab={},net=None,
                               detector=self.model,live=None)
        def post(step,**settings):
            data=json.dumps(dict(id=99,case='baskin',source='sim',step=step,**settings)).encode()
            req=SimpleNamespace(server=server,rfile=io.BytesIO(data),reply=lambda c,r:(c,r),
               headers={'Host':'test','Origin':'http://test','Content-Length':str(len(data))})
            return Handler.process_scenario(req)
        self.assertEqual(post(0,closed='false')[0],400)
        self.assertEqual(post(0,capacity=-1)[0],400)
        self.assertTrue(post(0,closed=True)[1]['sim']['closed'])
        self.assertEqual(post(1,closed=True,capacity=.4)[0],409)
        self.assertEqual(post(1,closed=True)[0],200)
