import unittest
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'training')]
from sinir_kiyas import vary,blind,new_scenes,paired,evaluate
from sinir import ProfileCNN,shade_profile
from aqua import Detector
from golge import shadow_fit


class ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net=Detector('cpu')

    def test_no_evidence_near_edge(self):
        im=np.full((192,160,3),140,np.uint8)
        z=np.zeros((192,10))
        for row in (7,183):
            z[row]=4
            for prev in (True,False):
                self.assertEqual(shade_profile(im,z,row,prev),prev)

    def test_flat_patch_and_one_inference(self):
        self.assertIsInstance(self.net,ProfileCNN)
        im=np.full((192,160,3),140,np.uint8)
        self.assertFalse(shadow_fit(np.ones((10,33,16,3)),np.full(10,90),np.arange(10)))
        before=self.net.calls
        self.assertIsNone(self.net.measure(im,16)[0])
        self.assertEqual(before+1,self.net.calls)
        self.assertTrue((im==140).all())

    def test_tinted_regressions(self):
        for fn in (vary,blind):
            rows=evaluate('regression',fn,self.net)['rows']['renkli_golge']
            self.assertEqual(len(rows),64)
            self.assertTrue(all(row[2]==0 for row in rows))

    def test_surface_recovery(self):
        groups=evaluate('regression',new_scenes,self.net)['rows']
        for name in ('bulanik_su','parlak_su'):
            for old,prior,new in groups[name]:
                if old==1 or prior==1:
                    self.assertEqual(new,1)

    def test_paired_water(self):
        rows=evaluate('regression',paired,self.net)['rows']['es_su']
        self.assertTrue(all(new==1 for _,prior,new in rows if prior==1))
