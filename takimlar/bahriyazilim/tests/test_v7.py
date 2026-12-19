from pathlib import Path
import sys
import json
import unittest
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'training')]
from ida import Climate, Live, Scenario, assess, archive, CASES, pixels
from ida_sina import compare
from aqua import Detector


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=Detector('cpu')

    def test_sensor_freshness(self):
        m=Live(lambda:(36,66))
        self.assertIsNone(m.get(3))
        m.step(4)
        self.assertEqual(m.get(5)['rh'],66)
        self.assertIsNone(m.get(6))
        for i in range(5,15):
            m.step(i)
        self.assertIsNotNone(m.get(14)['pred'])
        m.step(18)
        self.assertIsNone(m.get(18)['pred'])
        m.read=lambda:(36,101)
        m.step(19)
        self.assertIsNone(m.get(19))

    def test_forecast_timing(self):
        m=Climate()
        rows=[m.add(x,'archive') for x in archive()[:80]]
        self.assertIsNone(rows[8]['pred'])
        self.assertEqual(len(rows[9]['pred']),6)
        self.assertEqual(rows[38]['n'],0)
        self.assertEqual(rows[39]['n'],1)
        self.assertAlmostEqual(rows[39]['mae'][1],abs(rows[9]['pred'][3]-rows[39]['rh']),delta=.00012)
        self.assertEqual(compare(rows)['n'],41)
        self.assertAlmostEqual(rows[-1]['baseline'][0],compare(rows)['persistence'][0],delta=.00011)

    def test_invalid(self):
        for x in ((36,101),(float('nan'),50),(-41,50),(30,float('inf'))):
            with self.assertRaises(ValueError):
                Climate().add(x,'hdc')
        for case,src in [('seyir','file'),('bozuk','sim')]:
            with self.assertRaises(ValueError):
                Scenario(case,src)

    def test_fan_deadband(self):
        a=Climate()
        self.assertEqual([a.add((x,30),'sim')['fan'] for x in (41,42,41,40)], [False,True,True,False])

    def test_never_fake_hdc(self):
        s=Scenario('birlikte','hdc')
        r=s.tick(self.model)
        self.assertIsNone(r['air'])
        self.assertEqual(r['risk']['title'],'Eksik veri')
        self.assertEqual(assess({'cm':13,'state':'limit'},None)['severity'],2)

    def test_case_outputs(self):
        for case in CASES:
            with self.subTest(case=case):
                s=Scenario(case,'sim')
                for i in range(151):
                    r=s.tick(self.model)
                    if case=='kamera' and 30<=i<95:
                        self.assertIsNone(r['water']['cm'])
                        self.assertEqual(r['pump']['durum'],'askıda')
                        self.assertEqual(r['risk']['title'],'Eksik veri')
                json.dumps(r,allow_nan=False)
                self.assertIsNotNone(r['water']['cm'])
                self.assertEqual(r['air']['fan'],case in ('sicak','birlikte'))
                self.assertEqual(r['pump']['durum']=='çalışıyor',case in ('birlikte','baskin'))
                self.assertEqual(r['air']['damp'],case in ('nem','birlikte'))
                if case=='birlikte':
                    self.assertEqual(r['risk']['title'],'Çoklu risk')
                    self.assertEqual(r['risk']['severity'],2)

    def test_o1(self):
        from iklim_tekrar import board, score
        self.assertEqual(score(board())['forecast30']['n'],81)

    def test_archive(self):
        a=Climate()
        rows=[a.add(y,'archive') for y in archive()]
        result=compare(rows)
        self.assertEqual(result['n'],561)
        self.assertLess(result['mae'][0],.04)
        self.assertLess(result['mae'][1],.051)
