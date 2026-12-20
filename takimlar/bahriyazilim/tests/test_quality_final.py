import csv
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from training.quality_final import DOC, compare, packet, run
from training.quality_final_pond import Prefix, roughness
from training.quality_final_sonar import first_packet

class PairedSensors(unittest.TestCase):
    def test_forward_strict(self):
        t=np.array([100,160,180],np.int64)
        v=np.array([1.,np.nan,3.])
        when,_,ok=first_packet(t,v,np.array([60,100,160,180]))
        self.assertEqual(ok.tolist(),[True,False,True,False])
        self.assertEqual(when[:3].tolist(),[100,160,180])

    def test_sonar_deadline(self):
        t=np.array([300000001])
        _,_,ok=first_packet(t,np.array([1.]),np.array([0,1]))
        self.assertEqual(ok.tolist(),[False,True])

    def test_repeated_stamp(self):
        with self.assertRaises(ValueError):
            first_packet(np.array([4,4]),np.array([1,2]),np.array([0]))

    def test_bed_residual(self):
        y=np.arange(-8,9)
        z=100+y*.3
        flat=np.array([y*0.,y,z]).T
        self.assertLess(roughness(flat),1.e-10)
        flat[::2,2]+=.7
        self.assertGreater(roughness(flat),.2)
        self.assertTrue(np.isnan(roughness(flat[:9])))
        flat[:,1]=1.e4
        self.assertTrue(np.isnan(roughness(flat)))

    def test_archive_bound(self):
        f=Prefix(BytesIO(b'abcdefgh'),4)
        self.assertEqual(f.read(1000),b'abcd')
        self.assertEqual(f.read(1),b'')
        self.assertEqual(f.h.hexdigest(),hashlib.sha256(b'abcd').hexdigest())

    def test_doppler_validity(self):
        d=dict(ends=np.zeros((3,12)),packet=np.full((3,10),.1),error=np.ones((3,10,5)))
        slots=np.array([0,1,8])
        d['packet'][1,1]=.31
        d['error'][2,8,2]=-1.
        self.assertEqual(packet(d,slots)['valid'].tolist(),[True,False,False])
        self.assertEqual(packet(d,slots,offset=-100)['valid'].tolist(),[True,False,True])
        with self.assertRaises(ValueError):packet(d,slots+1)

    def test_clustering(self):
        self.assertEqual(compare([],[],[])['n'],0)
        s=compare([1.,1.,1.],[2.,2.,2.],[1,2,2])
        self.assertEqual((s['lower'],s['upper'],s['clusters']),(50.,50.,2))
        self.assertIsNone(compare([2.],[1.],[0])['lower'])
        self.assertIsNone(compare([1.],[0.],[0])['gain_percent'])
        with self.assertRaises(ValueError):compare([1.],[np.nan],[0])

    def test_reproduce_dvl(self):
        with TemporaryDirectory() as d:
            path=Path(d)/'dvl'
            run(path)
            for f in ('doppler.csv','sensitivity.csv','common.csv','paired.csv'):
                with (path/f).open() as actual, (DOC/'dvl'/f).open() as expected:
                    a=list(csv.DictReader(actual))
                    b=list(csv.DictReader(expected))
                    self.assertEqual(len(a),len(b))
                    for row,ref in zip(a,b):
                        self.assertEqual(row.keys(),ref.keys())
                        for key,v in row.items():
                            if ref[key]!=v:self.assertAlmostEqual(float(ref[key]),float(v),places=8)

    def test_clock_exclusion(self):
        from training.quality_final_clock import valid_clocks
        t=np.array([500,600,-2*10**9,-2*10**9+1,800,900],np.int64)
        rows,k=valid_clocks(t,1000)
        v=np.arange(len(rows),dtype=float)
        v[k]=np.nan
        stamp,_,ok=first_packet(t[rows],v,np.array([550,650,750,810],np.int64))
        self.assertEqual(ok.tolist(),[True,False,False,True])
        self.assertEqual(stamp.tolist(),[600,800,800,900])
        with self.assertRaises(ValueError):
            valid_clocks(t[:-2],1000)
