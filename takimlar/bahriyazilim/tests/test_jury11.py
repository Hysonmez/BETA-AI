import json,unittest
from types import SimpleNamespace
import numpy as np
from src.stream11 import PacketWindow
from src.quality11 import features,transform
from training.folds11 import split,mask_gyro
from training.audit11 import EVIDENCE,audit

class Model:
    def __init__(self,index=0):
        self.index=index
    def choose(self,*args):
        return SimpleNamespace(index=self.index)

def buffer(index=0):
    q=PacketWindow(20,Model(index))
    for s in (.1,.3,.5,.7):
        q.add(20+s,[s,0,0],.02,imu_stamp=20+s-.03)
    return q

class JuryTest(unittest.TestCase):
    def test_partition(self):
        for i in range(1,12):
            self.assertEqual(set(split(i)),set(range(1,12))-{i})
        with self.assertRaises(ValueError):
            split(12)

    def test_ablation(self):
        rng=np.random.default_rng(13)
        v=rng.normal(size=(5,3))
        a,b=[transform(features(v,g),np.ones(24)) for g in (np.ones(5),np.arange(5))]
        self.assertFalse(np.array_equal(a,b))
        np.testing.assert_array_equal(mask_gyro(a),mask_gyro(b))

    def test_folds(self):
        r=audit(EVIDENCE/'folds11')
        self.assertEqual(r['all']['n'],629)
        self.assertEqual(r['high']['n']+r['low']['n'],r['all']['n'])
        self.assertEqual(r['excluded'],3)
        self.assertEqual(r['all']['methods']['slow']['trips_won'],8)

    def test_origins(self):
        q=buffer(2)
        out=q.finish(20.9)
        self.assertEqual(out.index,2)
        self.assertEqual(out.velocity,(.5,0.,0.))
        self.assertAlmostEqual(out.stamp,20.5)
        self.assertAlmostEqual(out.age_s,.4)
        with self.assertRaises(RuntimeError):q.finish(21.)

    def test_broken_input(self):
        q=buffer()
        self.assertFalse(q.add(20.71,[1.,2.,np.nan],1,imu_stamp=20.7))
        self.assertFalse(q.add(20.79,[0.,0.,0.],0,imu_stamp=20.78))
        self.assertIsNone(q.finish(20.9).velocity)

    def test_late(self):
        self.assertEqual(buffer().finish(21.1).reason,'timing')

    def test_faulty_output(self):
        for i in (-1,4,True):
            self.assertEqual(buffer(i).finish(20.9).reason,'model_index')

    def test_imu_timestamp(self):
        q=buffer()
        q.add(20.85,[0.,0.,0.],.1,imu_stamp=20.75)
        self.assertEqual(q.finish(20.9).reason,'imu_skew')
