"""Local CPU regression checks for the common-window experiment."""
import unittest,json
import numpy as np
from src.input15 import features
from src.features09 import features as original
from src.model14 import training_layout
from src.predict15 import Predictor,TAGS,BASE,ROOT,one,band,take
from training.compare15 import read,quantile,choose,summarize

class V15Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset=read()

    def test_feature_identity(self):
        g=np.random.default_rng(42).normal(size=(8,20,3)).astype('f')
        for tag,f in [('gru',original),('cnn',training_layout)]:
            x,s=features(g,tag)
            a,b=f(g)
            np.testing.assert_allclose(x,a,atol=2e-5)
            np.testing.assert_allclose(s,b,atol=1e-6)

    def test_data_integrity(self):
        count={}
        for (g,key),(ix,x,y,t) in self.dataset.items():
            self.assertEqual(x.shape,(len(ix),89,3))
            self.assertGreaterEqual(np.min(np.diff(ix)),50)
            count[g]=count.get(g,0)+len(ix)
        self.assertEqual(count,dict(cal=270,dev=270,prior=163,seen=178,fresh=851,legacy=3262,mito=525))

    def test_nonoverlapping_calibration(self):
        for (k,name),v in self.dataset.items():
            if k=='dev':
                self.assertLess(v[0][-1]+11,self.dataset['cal',name][0][0]-79)

    def test_bad_input(self):
        for a in (np.zeros((1,19,3)),np.full((1,40,3),np.nan),np.zeros((1,80,4))):
            with self.assertRaises(ValueError):features(a,'cnn')
        with self.assertRaises(ValueError):Predictor('n/a')
        with self.assertRaises(ValueError):quantile([])

    def test_no_future(self):
        rows=self.dataset['prior','DMIAN-01'][1][:3]
        for name in TAGS+(BASE,):
            net=Predictor(name)
            j,mu,first=choose(net,rows)
            for n,step in enumerate(j):
                z=rows[n:n+1].copy()
                z[:,80+step:]=500
                js,m,f=choose(net,z)
                self.assertEqual(step,js[0])
                self.assertAlmostEqual(f[0],first[n],places=4)
                self.assertAlmostEqual(m[0],mu[n],places=4)

    def test_nine_onnx_files(self):
        rng=np.random.default_rng(17)
        for name in TAGS:
            net=Predictor(name)
            z=net.forecast(rng.normal(size=(5,net.width,3)).astype('f'))
            self.assertEqual(z.shape,(5,10))
            self.assertTrue(np.all(z>=0))
            self.assertGreater(len(np.unique(z,axis=0)),1)

    def test_limits(self):
        x=np.arange(10,0,-1)[None,:]
        self.assertFalse(take(x,8)[0])
        self.assertTrue(take(x,9)[0])
        with self.assertRaises(ValueError):take(x,10)
        self.assertEqual(quantile([(2.,3.)]),0)
        self.assertEqual(quantile([(1.,1.),(1.,4.)]),0)

    def test_double_failure(self):
        r=dict(first=2.,value=2.,advised=True,ok=False,late=True,first_hat=1.,
               possible=True,delay_ms=921.,upper=1.4,mu=.8)
        s=summarize([r])
        self.assertEqual((s['wrong'],s['late_yes'],s['both'],s['correct_ontime']),(1,1,1,0))
