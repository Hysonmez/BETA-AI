from pathlib import Path
import sys
import unittest
import numpy as np
from tempfile import TemporaryDirectory
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from aqua import features
from prova import run,load


class Offline(unittest.TestCase):
    def test_sampling(self):
        image=np.random.default_rng(17).integers(0,256,size=(288,320,3),dtype='uint8')
        rows=[int((y+.5)*288/192) for y in range(192)]
        small=image[rows,1::2,:]
        np.testing.assert_array_equal(features(image),features(small))

    def test_missing_counts_as_miss(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            rgb=np.full((3,192,160,3),230,np.uint8)
            rgb[0,96:,:]=[80,140,180]
            np.savez(root/'cases.npz',rgb=rgb,t=[0.,.2,.4],
                     ref_cm=[8.,8.,np.nan],span=16.,limit=12.)
            r=run(root,root/'out')
            self.assertEqual(r['metrik_degeri'],.5)
            self.assertEqual(r['ek_metrikler']['kapali'],1)

    def test_unsorted(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'bad.npz'
            np.savez(p,rgb=np.zeros((2,192,160,3),np.uint8),t=[2.,1.],
                     ref_cm=[2.,3.],span=16.,limit=12.)
            with self.assertRaises(ValueError):
                load(p)
