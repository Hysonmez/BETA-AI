"""CPU-only component checks, synthetic input and frozen development metadata."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.ready110 import DOC,MODEL,ROOT,GAP,Predictor,approve,check


class ReadyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=Predictor()
        t=np.arange(300)/100
        cls.raw=np.column_stack((1.2*np.sin(4*t),.3*np.cos(7*t),.1*t,
                                 np.sin(2*t),.2*np.sin(5*t),9.8+.3*np.cos(2*t))).astype('f')

    def test_calibration_history(self):
        for file in (DOC/'lock.sha256',DOC/'nominal/lock.sha256'):
            for line in file.read_text().splitlines():
                sha,rel=line.split('  ',1)
                path=ROOT/rel
                if file.parent.name=='nominal':
                    if rel=='src/ready110.py':
                        path=file.parent/'initial.txt'
                    if rel=='model/v110/ready/policy.json':
                        path=file.parent/'policy.json'
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),sha,rel)
        nominal=json.loads((DOC/'calibration.json').read_text())
        operating=json.loads((MODEL/'policy.json').read_text())
        self.assertEqual(operating['gap'],GAP)
        phase=json.loads((DOC/'phases.json').read_text())
        for name in ('offer','watch'):
            self.assertEqual(nominal[name]['eligible'],0)
            self.assertEqual(phase[name]['winner']['policy'],operating[name])
            self.assertTrue(phase[name]['winner']['valid'])
            self.assertFalse(phase[name]['limited'])

    def test_structure(self):
        self.assertEqual(GAP,2)
        model=self.model
        self.assertEqual(model.engine.get_inputs()[0].name,'raw')
        self.assertEqual(model.engine.get_inputs()[0].shape[1:],[200,6])
        self.assertEqual(model.engine.get_outputs()[0].shape[1:],[3])
        self.assertEqual(model.engine.get_providers(),['CPUExecutionProvider'])

    def test_synthetic_slots(self):
        batch=[]
        for slot in range(9):
            target=210+10*slot
            end=target-GAP
            prefix=self.raw[:end].copy()
            history=prefix[-200:]
            self.assertEqual(len(history),200)
            z=self.model.infer(history)
            self.assertEqual(set(z),{'mu','upper','prob','offer','watch'})
            self.assertTrue(0<=z['mu']<=z['upper'])
            self.assertTrue(0<=z['prob']<=1)
            self.assertIs(type(z['offer']),bool)
            self.assertIs(type(z['watch']),bool)
            if z['offer']:
                self.assertTrue(z['watch'])
            np.testing.assert_array_equal(prefix,self.raw[:end])
            # Alter both preparation samples and the entire forecast interval.
            changed=self.raw.copy()
            changed[end:]=np.nan
            self.assertEqual(self.model.infer(changed[end-200:end].astype('d')),z)
            batch.append(history)
        ref=self.model.engine.run(None,{'raw':np.array(batch)})[0]
        for x,r in zip(batch,ref):
            z=self.model.infer(x)
            np.testing.assert_allclose([z['mu'],z['upper'],z['prob']],r,atol=2.e-4,rtol=2.e-4)

    def test_limits(self):
        for rule in (self.model.strict,self.model.monitor):
            p=rule['p']
            q=rule['maximum']
            self.assertTrue(approve(q,q,p,rule))
            self.assertFalse(approve(q,q,np.nextafter(p,0.),rule))
            self.assertFalse(approve(q,np.nextafter(q,2.),p,rule))
        self.assertFalse(approve(0.,0.,1.,None))
        for rule in ({'p':1.,'maximum':1.1},{'p':.95,'maximum':2.},{'p':.90}):
            with self.assertRaises(ValueError):
                check(rule)

    def test_invalid_inputs(self):
        for x in (self.raw[:199],self.raw[:201],self.raw[:200,:3],
                  np.full((200,6),np.inf),np.full((200,6),np.nan)):
            with self.assertRaises(ValueError):
                self.model.infer(x)
        for channel,value in ((0,2001.),(5,-201.)):
            x=self.raw[:200].copy()
            x[0,channel]=value
            with self.assertRaises(ValueError):
                self.model.infer(x)

    def test_mismatched_model(self):
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            (folder/'policy.json').write_bytes((MODEL/'policy.json').read_bytes())
            (folder/'ready.onnx').write_bytes(b'wrong')
            with self.assertRaises(ValueError):
                Predictor(folder)


if __name__=='__main__':
    unittest.main()
