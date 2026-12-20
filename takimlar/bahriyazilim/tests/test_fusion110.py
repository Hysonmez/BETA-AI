"""Single-row ONNX parity with the frozen V1.9 default. No training data needed."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from src import fusion19 as reference
from src.fusion110 import Forecast, MODEL
from src import wave17, stop16


class FusionParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = Forecast()
        cls.params = reference.load_weights()

    def compare(self,g,z):
        # Compare batch-one to batch-one, including all intermediate outputs
        # consumed by trajectory calibration and risk diagnostics.
        a = g.copy()
        b = z.copy()
        actual = self.f(g,z)
        expected = reference.forecast(self.params,g,z)[0]
        np.testing.assert_array_equal(a,g)
        np.testing.assert_array_equal(b,z)
        self.assertEqual(actual.shape,(9,))
        self.assertEqual(actual.dtype,np.float64)
        np.testing.assert_allclose(actual,expected,rtol=2e-10,atol=2e-10)
        self.assertAlmostEqual(float(actual[3:6].sum()),1.,places=13)
        self.assertTrue(0<=actual[1]<=1)
        self.assertTrue((actual>=0).all())
        self.assertGreaterEqual(actual[2],.025+.05*actual[0]-1e-12)
        self.assertEqual(bool(actual[0]+actual[2]<=1.5),bool(expected[0]+expected[2]<=1.5))

    def test_runtime_contract_and_checksum(self):
        info = json.loads((MODEL/'manifest.json').read_text())
        self.assertEqual((info['ir'],info['opset'],info['dtype']),(7,13,'double'))
        engine = self.f.engine
        self.assertEqual(engine.get_providers(),['CPUExecutionProvider'])
        self.assertEqual([(v.name,v.shape,v.type) for v in engine.get_inputs()],
                         [('g',[1,20,3],'tensor(double)'),('z',[1,2,31],'tensor(double)')])
        self.assertEqual(engine.get_outputs()[0].shape,[9])
        with patch.object(Path,'read_bytes',return_value=b'changed'):
            with self.assertRaisesRegex(ValueError,'parameters changed'):
                Forecast()

    def test_extremes_of_oscillator_and_angular_frequency(self):
        t=np.arange(20,dtype='d')
        z=np.ones((1,2,31))
        for f in (0.,1.e-5,.1,.5,1.,2.5,4.9,4.999999,5.):
            for scale in (.0001,1.,999.):
                a=np.cos(t*f*(2*np.pi/10))*scale
                g=np.column_stack((a,a*.2,-a*.7))[None]
                with self.subTest(f=f,scale=scale):
                    self.compare(g,z)
        self.compare(np.zeros((1,20,3)),np.zeros((1,2,31)))
        self.compare(np.full((1,20,3),1000.),np.full((1,2,31),1000.))

    def test_random_scales_strides_and_state_independence(self):
        rng=np.random.default_rng(119)
        g=rng.normal(size=(1,20,3))
        z=rng.random(size=(1,2,31))
        first=self.f(g,z)
        for i in range(256):
            x=(rng.normal(size=(1,20,6))*10**rng.uniform(-6,2)).clip(-1000,1000)
            y=rng.normal(size=(1,2,62))*20.
            y[:,:,:20]=abs(y[:,:,:20])
            dtype='f' if i%2 else 'd'
            self.compare(x.astype(dtype)[:,:,::2],y.astype(dtype)[:,:,::2])
        np.testing.assert_array_equal(self.f(g,z),first)

    def test_actual_expert_outputs_on_synthetic_histories(self):
        rng=np.random.default_rng(130)
        g=rng.normal(size=(40,20,3))*np.geomspace(.01,80.,40)[:,None,None]
        z=np.stack([wave17.Network().infer(g),
                    stop16.Network(stop16.Settings.load().seed).infer(g)],axis=1)
        for i in range(len(g)):
            self.compare(g[i:i+1],z[i:i+1])

    def test_invalid_values_and_shapes(self):
        g=np.zeros((1,20,3))
        z=np.ones((1,2,31))
        for a,b in ((g[0],z),(g,z[0]),(g[:,:19],z),(g,z[:,:,:30]),
                    (g+1000.1,z),(g-1000.1,z),(g,-z)):
            with self.assertRaises(ValueError):
                self.f(a,b)
        for value in (np.nan,np.inf,-np.inf):
            for k in (0,1):
                arrays=g.copy(),z.copy()
                arrays[k].flat[-1]=value
                with self.assertRaises(ValueError):
                    self.f(*arrays)


if __name__=='__main__':
    unittest.main()
