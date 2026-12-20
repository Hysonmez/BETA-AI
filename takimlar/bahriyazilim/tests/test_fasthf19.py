"""Board-compatible checks for the packaged HF graph. No PyTorch or ONNX imports."""
import json
import unittest

import numpy as np

from src import fasthf19 as fast, hf19
from training.confirm17 import DATA, load


class BundledHighRate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.new=fast.Predictor()

    def test_contract(self):
        session=self.new.engine
        self.assertEqual(self.new.cutoff,.98)
        self.assertEqual(session.get_providers(),['CPUExecutionProvider'])
        self.assertEqual([(a.name,a.type,a.shape) for a in session.get_inputs()],
                         [('raw','tensor(float)',[1,80,3])])
        self.assertEqual([(a.name,a.type,a.shape) for a in session.get_outputs()],
                         [('scores','tensor(double)',[1,3])])
        self.assertEqual(json.loads(fast.REPORT.read_text())['original'],json.loads(fast.POLICY.read_text()))

    def test_invalid(self):
        for raw in (np.zeros((1,80,3)),np.zeros((79,3)),np.zeros((80,4)),np.zeros((81,3)),
                    np.full((80,3),np.nan),np.full((80,3),np.inf),np.full((80,3),-2010)):
            with self.assertRaises(ValueError):
                self.new.infer(raw)

    def test_history_and_units(self):
        old=hf19.Predictor()
        t=np.arange(80)/100.
        v=np.stack([np.sin(2*np.pi*t),t,2*t],1)
        for raw in (np.zeros((80,3)),v,np.asfortranarray(v),v*50,v[::-1],v*.01):
            before=old.infer(raw)
            after=self.new.infer(raw)
            self.assertEqual(before.keys(),after.keys())
            self.assertEqual(before['offer'],after['offer'])
            np.testing.assert_allclose([before[k] for k in ('mu','upper','prob')],
                                       [after[k] for k in ('mu','upper','prob')],rtol=2.e-5,atol=5.e-6)

    def test_recorded_slots(self):
        count=0
        with np.load(hf19.DOC/'replay/trace.npz',allow_pickle=False) as archive:
            for item in json.loads((DATA/'manifest.json').read_text()):
                raw=load(item)[0]
                check=archive[item['key']].reshape(-1,3)
                outputs=[self.new.infer(h[10*j:10*j+80,:3]) for h in raw for j in range(9)]
                got=np.array([[a['mu'],a['upper'],a['prob']] for a in outputs])
                np.testing.assert_allclose(got,check,rtol=2.e-5,atol=5.e-6)
                for col,threshold in ((0,1.5),(1,1.5),(2,.9),(2,.98)):
                    cmp=np.greater_equal if col==2 else np.less_equal
                    np.testing.assert_array_equal(cmp(got[:,col],threshold),cmp(check[:,col],threshold))
                np.testing.assert_array_equal([d['offer'] for d in outputs],
                                               (check[:,0]<=1.5)&(check[:,2]>=.98))
                count+=len(outputs)
        self.assertEqual(count,12483)


if __name__=='__main__':
    unittest.main()
