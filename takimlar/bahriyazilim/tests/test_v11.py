import hashlib
import json
import unittest
from unittest.mock import patch
import numpy as np
from src.archive11 import Archive, monitor
from src.quality11 import Scorer, features, transform, pack, verified
from src.predict09 import Candidate
from src.task import ROOT
from src.parallel11 import replay, student_tensor, infer_many
from src.student09 import Student
from training.score11 import read, choices, GROUPS
from training.archive11 import evaluate


class QualityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net=Scorer()
        cls.stu=Student()
        cls.gru=Candidate()
        cls.records=list(read(12))
        cls.g=np.load(ROOT/'data/motion11-12.npz')['g'][:19]

    def test_frozen(self):
        for line in (ROOT/'docs/plan11.sha256').read_text().splitlines():
            digest,path=line.split(None,1)
            self.assertEqual(digest,hashlib.sha256((ROOT/path).read_bytes()).hexdigest())

    def test_disjoint(self):
        train=set(json.loads((ROOT/'docs/fit11.json').read_text())['train'])
        for name,ids in GROUPS.items():
            self.assertFalse(set(ids)&train)
            for other,other_ids in GROUPS.items():
                if name!=other:
                    self.assertFalse(set(ids)&set(other_ids))

    def test_actual_choice(self):
        for ix,t,v,r,y,total in self.records:
            j=self.net.choose(t,v,r)
            self.assertAlmostEqual(t[j.index]+j.age_s,.9)
            self.assertEqual(j.index,choices(t,v,r,self.net)[0]['neural'])

    def test_cell_equality(self):
        for _,t,v,r,y,total in self.records[:8]:
            x=features(v,r)
            separate=[self.net.scores(row[None])[0] for row in x]
            np.testing.assert_allclose(self.net.scores(x),separate,atol=2.e-6)

    def test_full_buffer(self):
        x=np.ones((16,48),'f')
        self.assertEqual(pack(x).shape,(1,48,4,4))
        for bad in (np.zeros((17,48)),np.zeros((0,48)),np.ones((16,47))):
            with self.assertRaises(ValueError):
                pack(bad)

    def test_invalid(self):
        for t in ([],[.2,.1],[.1,.1],[.901],[-.01],[np.nan],[np.inf]):
            with self.assertRaises(ValueError):
                self.net.choose(t,np.zeros((len(t),3)),np.ones(len(t)))
        for val in (np.nan,np.inf,-1.):
            with self.assertRaises(ValueError):
                features(np.zeros((1,3)),np.array([val]))

    def test_no_fallback(self):
        with patch('onnxruntime.get_available_providers',return_value=['CPUExecutionProvider']):
            with self.assertRaises(RuntimeError):
                Scorer('tidl16')

    def test_budget(self):
        self.assertIsNone(verified([0],[1.500001]))
        self.assertEqual(verified([0,.9],[1.7,1.5]).index,1)
        self.assertIsNone(verified([0],[.1],available=[False]))

    def test_deadline(self):
        for t,expected in ((.9,'retained'),(.901,'withheld')):
            buf=Archive()
            for i in range(9):
                self.assertEqual(buf.add(.1*i,2.)['state'],'collecting')
            self.assertEqual(buf.add(t,.01)['state'],expected)
            with self.assertRaises(RuntimeError):
                buf.add(t,.0)

    def test_invalid_gap(self):
        buf=Archive()
        buf.add(0.,1.7)
        self.assertEqual(buf.add(.25,.1)['state'],'invalid')

    def test_reset(self):
        def history():
            for i in range(24):
                if i==21:
                    yield dict(t=i*.1,fault='missing')
                else:
                    yield dict(t=i*.1,g=[.1,0,0],rms=.1)
        events=list(monitor(history(),self.gru))
        self.assertIn('reset',[r['state'] for r in events])
        self.assertNotIn('retained',[r['state'] for r in events])

    def test_imu_budget_is_not_prediction(self):
        results=evaluate(GROUPS['prior'])['all']
        self.assertEqual(results['forecasts'],0)
        self.assertEqual(results['retained'],20)
        self.assertEqual(results['requests'],173)
        self.assertEqual(results['crosscheck']['imu3']['within'],17)

    def test_student_one_and_tail(self):
        for n in (1,5,16,19):
            x=self.g[:n]
            a,_,_=replay(self.stu,x,packed=False)
            b,_,_=replay(self.stu,x)
            np.testing.assert_array_equal(a,b)
        with self.assertRaises(ValueError):
            student_tensor(self.g[:17,:20])

    def test_independence(self):
        a=self.g[:16,:20].copy()
        p,s=infer_many(self.stu,a)
        a[1:]*=2.
        q,u=infer_many(self.stu,a)
        np.testing.assert_array_equal(p[0],q[0])

    def test_hybrid_cpu(self):
        a,_,_=replay(self.stu,self.g)
        audit={}
        b,_,_=replay(self.stu,self.g,check=self.stu,audit=audit)
        np.testing.assert_array_equal(a,b)
        self.assertGreaterEqual(audit['cpu_rechecked'],0)

    def test_dvl_quality_holdout(self):
        # Regression against the recorded experiment, including its adverse outcomes.
        errors=[]
        for i in GROUPS['confirm']:
            for _,t,v,r,y,total in read(i):
                j=self.net.choose(t,v,r).index
                errors.append([y[0],y[j]])
        self.assertEqual(len(errors),182)
        a,b=np.asarray(errors).T
        self.assertEqual(int((a<b).sum()),39)
        self.assertAlmostEqual(100*(1-b.mean()/a.mean()),29.883526,places=4)
