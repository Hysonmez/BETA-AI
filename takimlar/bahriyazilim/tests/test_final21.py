"""Falsification checks for paired comparisons, clocks and archived results."""
import csv
import json
import unittest
import numpy as np
from training import final21 as f
from training.curve_final21 import grid
from training.soak_final21 import percent


def rows(path):
    with path.open() as src:return list(csv.DictReader(src))


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net=f.Team().tap.detector.net
        cls.dev=next(f.development())[6]

    def test_policy_manifest(self):
        f.frozen()
        self.assertEqual(f.digest(f.DOC/'sabit.sha256'),f.LOCK)

    def test_future_cannot_change_a_closed_decision(self):
        raw=self.dev.copy()
        points,typical=f.point_predictions(raw,self.net)
        for i in range(8):
            changed=raw.copy()
            changed[i*10+200:]=0
            updated,median=f.point_predictions(changed,self.net)
            self.assertEqual(typical,median)
            for name in f.POINTS:
                np.testing.assert_array_equal(points[name][:i+1],updated[name][:i+1])

    def test_constant_angular_velocity(self):
        a=np.tile([.9,1.2,0.,0.,0.,9.81],(280,1))
        pred,median=f.point_predictions(a,self.net)
        self.assertAlmostEqual(median,1.5)
        for name in ('ma5','threshold','kalman'):np.testing.assert_allclose(pred[name],1.5)

    def test_deadline_and_abstention(self):
        v=np.array([[1.51,1.5,1.1]+[0.]*6,[2.]*9])
        y=np.array([[2.,1.5,1.]+[0.]*6,[0.]*9])
        dt=np.array([[0.,.9000002,1.0]+[1.1]*6,[0.]*9])
        self.assertEqual(f.first(v[0],0.),1)
        self.assertEqual(f.first(v[0],.20),2)
        self.assertEqual(f.first(v[1],0.),-1)
        r=grid(v,y,dt)[150]
        self.assertEqual((r['correct'],r['wrong'],r['offered']),(0,1,1))

    def test_time_selection_never_stitches_gaps(self):
        t=np.arange(240000,dtype=np.int64)*10_000_000
        t[130000:]+=20_000_000
        runs,long=f.select(t)
        self.assertFalse(long)
        self.assertEqual(runs,[(0,130000),(130000,240000)])

    def test_first_long_segment_and_limit(self):
        t=np.arange(600000,dtype=np.int64)*10_000_000
        t[1000:]+=20_000_000
        t[190000:]+=20_000_000
        runs,long=f.select(t)
        self.assertTrue(long)
        self.assertEqual(runs,[(1000,190000)])
        runs,long=f.select(t[190000:])
        self.assertEqual(runs,[(0,360000)])

    def test_invalid_clock(self):
        for t in (np.arange(10)*.01, np.arange(10,dtype=np.int64)*1000,
                  np.array([0,10000000,20000000,20000000],dtype=np.int64)):
            with self.assertRaises(ValueError):f.partitions(t)

    def test_external_archive_and_transform(self):
        study=json.loads((f.DOC/'pos/meta.json').read_text())
        origin=json.loads((f.DOC/'quality/pond/source.json').read_text())
        self.assertEqual(origin['imu']['derived_sha256'],study['sha256'])
        self.assertEqual(origin['decisions'],f.digest(f.DOC/'pos/requests.csv'))
        self.assertEqual(origin['imu']['sequence_gaps']+origin['imu']['timing_gaps'],0)
        self.assertEqual(study['clock_segments'],1)
        self.assertTrue(1800<=study['duration_s']<=3600)

    def test_decisions_match_four_v21_replays(self):
        fresh=rows(f.DOC/'known/requests.csv')
        for name in f.PROFILES:
            baseline=rows(f.ROOT/'docs/v21/replay'/name/'requests.csv')
            db={(r['group'],r['key'],r['ix']):r for r in baseline if r['group'] in f.GROUPS}
            self.assertEqual(len(db),len(fresh))
            for row in fresh:
                older=db[(row['group'],row['key'],row['ix'])]
                for model,prefix in ((name,''),('v20','old_')):
                    expected=int(older[prefix+'yes'])*(2*int(older[prefix+'ok'])-1)
                    self.assertEqual(int(row[model+'_result']),expected)
                    self.assertEqual(int(row[model+'_slot']),int(older[prefix+'slot']) if expected else -1)

    def test_recount(self):
        for case,n in [('pos',601),('known',2655),('gxmti',698)]:
            folder=f.DOC/case
            self.assertEqual(json.loads((folder/'meta.json').read_text())['analysis'],f.digest(f.ROOT/'training/final21.py'))
            rr=rows(folder/'requests.csv')
            self.assertEqual(len(rr),n)
            for r in rows(folder/'comparison.csv'):
                if r['group']!='all':continue
                records=[p for p in rr if r['motion']=='all' or p['motion']==r['motion']]
                scores=[int(p[r['method']+'_result']) for p in records]
                for label,flag in [('correct',1),('wrong',-1),('abstain',0)]:
                    self.assertEqual(scores.count(flag),int(r[label]))
                self.assertEqual(sum(int(p['reachable']) for p in records)-scores.count(1),int(r['missed']))

    def test_resource_intervals(self):
        self.assertEqual(percent((20,10),(40,15)),75.)
        self.assertIsNone(percent(None,(40,15)))
        self.assertIsNone(percent((10,8),(10,8)))
