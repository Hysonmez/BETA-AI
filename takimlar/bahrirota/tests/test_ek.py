"""Identity checks only. Do not tune to any measured success rate."""
import sys
from pathlib import Path
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.append(str(ROOT/'training'))
from sinir_seti import scenario
from prova import load


class ChallengeClips(unittest.TestCase):
    def test_frozen_geometry(self):
        for i,name in enumerate(('egik','yansima','golge')):
            f=ROOT/'test-seti/ek'/(name+'.npz')
            x,t,ref,span,limit,dry=load(f,with_dry=True)
            self.assertEqual((span,limit,len(t)),(16.,12.,60))
            np.testing.assert_array_equal(t,np.arange(60)/5)
            regenerated,levels,missing=zip(*scenario(i))
            np.testing.assert_allclose(x,np.stack(regenerated),atol=1,rtol=0)
            np.testing.assert_allclose(ref,levels,equal_nan=True)
            np.testing.assert_array_equal(dry,missing)

    def test_no_train_import(self):
        with np.load(ROOT/'test-seti/ek/golge.npz',allow_pickle=False) as data:
            self.assertEqual(set(data.files),{'rgb','t','ref_cm','su_yok','span','limit'})
            self.assertTrue(data['su_yok'].all())
            self.assertTrue(np.isnan(data['ref_cm']).all())
