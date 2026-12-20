"""Secondary audit checks, distinct from the ten runtime tests sent to O1-11."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from training.approval_verify import BOARD, ap, independent_ranges, records, check_rows, uncertainty
from hizli.akis_onay import recorded, verify, run, Planner, Birlesik, ROOT


class TestApprovalEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = records(BOARD)

    def test_ap_ties_are_grouped(self):
        self.assertAlmostEqual(ap([1,0,1], [1,1,2]), .5*.5+.5*(2/3))
        self.assertAlmostEqual(ap([0,1,1], [1,1,2]), .5*.5+.5*(2/3))
        self.assertIsNone(ap([0,0],[1,2]))
        self.assertAlmostEqual(ap([0,1,1], [5,2,4]),1.)

    def test_splits(self):
        self.assertEqual(independent_ranges(), dict(ranges=10,excluded=0))
        for key,n in [('main',10),('new',4)]:
            stats=uncertainty(key,self.groups[key])
            self.assertEqual(stats['voyages'],n)
            self.assertEqual(len(stats['omit_one_delta']),n)

    def test_baselines_use_the_past(self):
        from training.approval_audit import trials
        rows=[dict(r) for r in self.groups['new']]
        check_rows('new',rows)
        _, (_, _, x, *_) = next(trials('new'))
        for i,history in enumerate(x):
            end=20+rows[i]['slot']
            vector=history[end-1].astype('d')
            self.assertAlmostEqual(rows[i]['history_1_score'], np.linalg.norm(vector))
            for n in (5,20):
                v=history[end-n:end].astype('d')
                self.assertAlmostEqual(rows[i][f'history_{n}_score'],np.linalg.norm(v)/np.sqrt(n))

    def test_modified_target_detected(self):
        rows=self.groups['new'].copy()
        rows[0]=dict(rows[0],measured=rows[0]['measured']+1.)
        with self.assertRaisesRegex(ValueError,'target or clock'):
            check_rows('new',rows)

    def test_contiguous_streams(self):
        files=sorted((ROOT/'data/akis').glob('*.npz'))
        self.assertEqual(len(files),2)
        app=Planner(Birlesik())
        with TemporaryDirectory() as tmp:
            for f in files:
                summary,rows=run(recorded(f),app,'replay',f.stem,Path(tmp))
                self.assertEqual(summary['labelled'],71)
                verify(f,BOARD/'pairs.csv',rows,summary)
                with self.assertRaises(ValueError):
                    verify(f,BOARD/'pairs.csv',rows[:-1],summary)
                rows[-1]['slot']+=1
                with self.assertRaises(ValueError):
                    verify(f,BOARD/'pairs.csv',rows,summary)

    def test_incomplete_and_invalid_telemetry(self):
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/'trace.npz'
            for t in (np.array([.1,.1]), np.array([.1,.4]), np.array([.1,np.nan])):
                np.savez(f,t=t,g=np.ones((2,3)),rms=np.ones(2))
                with self.assertRaises(ValueError):
                    recorded(f)
            with self.assertRaises(ValueError):
                run(iter([dict(t=.1,fault='gap')]),Planner(Birlesik()),'replay','trial',Path(tmp))


if __name__=='__main__':
    unittest.main()
