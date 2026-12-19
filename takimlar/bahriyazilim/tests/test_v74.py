import sys
import unittest
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'training')]
from deney74 import negative, PairNet
from cift74 import ARMS, Output, scene, arms
from puan74 import (check_trace, episodes, quality, evaluate, paired, a3k_report,
                     read, report, rows)
from ortam74 import assess, replace_horizon
from kanit74 import inputs, compare


class Validation(unittest.TestCase):
    def test_plan_and_inputs(self):
        inputs()
        values=[negative(i/5)[0] for i in range(9000)]
        self.assertEqual(values.count(None),1500)
        self.assertEqual(max(values[1500:]),11.55)
        self.assertTrue(all(0<x<12 for x in values[1500:]))

    def test_matched(self):
        left,t,l=scene(15,False)
        right,u,r=scene(15,True)
        self.assertTrue(np.array_equal(left[:70],right[:70]))
        self.assertTrue(np.array_equal(t,u))
        self.assertEqual(l[:70],r[:70])
        self.assertLess(max(l[10:]),12)
        self.assertGreater(max(r[10:]),12)
        self.assertFalse(np.array_equal(left[70:],right[70:]))

    def test_future_cannot_change_prefix(self):
        net=PairNet('cpu')
        a,t,_=scene(4,True)
        b=a.copy()
        b[40:]=255-a[40:]
        left=arms(net,a[:45],t[:45],ARMS,150)
        right=arms(net,b[:45],t[:45],ARMS,150)
        self.assertEqual(net.calls,70)
        for tag in ARMS:
            self.assertEqual(left[tag][:30],right[tag][:30])

    def test_wrong_input_rejected(self):
        net=PairNet('cpu')
        x=np.zeros((1,6,192,10),np.float32)
        cache=[]
        Output(net,'net',cache,10).infer(x)
        with self.assertRaises(ValueError):
            Output(net,'off',cache,10).infer(x+1)

    def test_missing_frame_penalty(self):
        r=quality([None,.5,.501,.2])
        self.assertEqual((r['frames'],r['read'],r['missed'],r['hit05']),(4,3,1,2))
        self.assertIsNone(quality([None])['mae'])

    def test_alarm_accounting(self):
        self.assertEqual(episodes([True,True,False,True,True,False]),[0,3])
        trace=[[11,'near',False],[None,'unseen',False],[12,'limit',True]]
        r=evaluate([dict(pair=1,truth=[11,11,11],arms={'net':trace}),
                    dict(pair=2,truth=[11,12,13],arms={'net':trace})],'net')
        self.assertEqual((r['false_limit'],r['detected'],r['miss'],r['negative_near']),(1,1,0,1))
        self.assertEqual(r['delay_s'][0],.2)
        with self.assertRaises(ValueError):
            check_trace([[None,'unseen',True]],1)

    def test_paired_denominator(self):
        rec={'pair':10,'truth':[10,11],
             'arms':{'net':[[10,'steady',False],[None,'unseen',False]],
                     'off':[[9,'steady',False],[11,'steady',False]]}}
        r=paired([rec,rec],'off')
        self.assertEqual(r['pairs'],1)
        self.assertEqual(r['common'],2)
        self.assertEqual(r['ci95'],[-1.,-1.])

        self.assertEqual(r['hit05']['extra'],0)
        self.assertEqual(r['hit05']['ties'],1)
        rec['arms']['off'][1][0]=None
        hit=paired([rec],'off')['hit05']
        self.assertEqual(hit['ci95_pp'],[50.,50.])
        self.assertEqual(hit['wins'],1)

    def test_no_horizon(self):
        self.assertEqual(replace_horizon(None,[(i,2*i) for i in range(10)]),(7,14,7,14))

    def test_hdc_replay(self):
        old=rows(ROOT/'docs/v73/sensor.jsonl')
        r=assess(old)
        self.assertEqual(r['targets'],141)
        self.assertIsNone(r['methods']['last']['ci95'])
        self.assertLess(r['replay_max'],.00101)
        old[56]['t']=old[40]['t']
        with self.assertRaises(ValueError):
            assess(old)

    def test_check_summary(self):
        with self.assertRaises(ValueError):
            compare(dict(metric=[1,3]),dict(metric=[1,4]))
        with self.assertRaises(ValueError):
            compare([1,2],[1])

    def test_charts_are_from_records(self):
        from akis74 import graphic
        from grafik74 import draw, BASE
        self.assertEqual(graphic(),(BASE/'akis.svg').read_text())
        self.assertEqual(draw(rows(BASE/'cpu/pairs.jsonl')[52:54]),
                         (BASE/'deney26.svg').read_text())

    def test_watch_recomputed(self):
        from puan74 import watch_report
        w=watch_report(ROOT/'docs/v74/watch')
        self.assertEqual(len(w['parts']),6)
        self.assertEqual(w['wet']['frames'],7500)
        self.assertEqual(sum(p['water']['read'] for p in w['parts']),w['wet']['read'])
        self.assertEqual(w['parts'][0]['water']['frames'],0)

    def test_frozen_cpu(self):
        path=ROOT/'docs/v74/cpu'
        m=report(path)
        self.assertEqual(m['total']['net']['frames'],10800)
        self.assertEqual(m['total']['net']['positive'],60)
        self.assertEqual(m['total']['net']['negative'],60)
        a=read(path/'a3k.json')
        a['t'][3]=a['t'][2]
        with self.assertRaises(ValueError):
            a3k_report(a)
