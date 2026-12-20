"""Parity on real streaming decisions is checked by gru_tam. These cover the adapter API."""
import concurrent.futures,unittest
import numpy as np
from src.predict09 import Candidate as Original
from gru_tam import Candidate
from src.mission10 import Planner

class FastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.slow=Original()
        cls.fast=Candidate()
    def setUp(self):self.rng=np.random.default_rng(8213)
    def same(self,x):
        a,scale=self.slow.scores(x)
        b,s=self.fast.scores(x)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(scale,s)
    def test_history_types(self):
        for x in [np.zeros((20,3)),np.ones((20,3)),np.full((20,3),-1),self.rng.normal(size=(40,3))[::2],
                  self.rng.normal(size=(3,20)).T, self.rng.normal(size=(20,3)).tolist()]:
            self.same(x)
    def test_disjoint_output(self):
        x=self.rng.normal(size=(20,3))
        first=self.fast.scores(x)[0]
        copy=first.copy()
        second=self.fast.scores(x+10)[0]
        self.assertFalse(np.shares_memory(first,second))
        np.testing.assert_array_equal(first,copy)
    def test_invalid(self):
        for x in [np.zeros((20,2)), np.zeros((1,20,3)), np.zeros((0,3)), np.zeros((19,3)),
                  np.full((20,3),np.inf),np.full((20,3),np.nan)]:
            self.assertRaises(ValueError,self.fast.scores,x)
    def test_random(self):
        for amp in (0.,1.e-7,.3,1.,1.5,3.,20.,70.):
            for _ in range(50):self.same(amp*self.rng.normal(size=(20,3)))
    def test_concurrent(self):
        xs=self.rng.normal(size=(256,20,3)).astype('f')
        ys=[self.slow.scores(x) for x in xs]
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for (a,b),(c,d) in zip(ys,pool.map(self.fast.scores,xs)):
                np.testing.assert_array_equal(a,c)
                self.assertEqual(b,d)
    def test_selection(self):
        g=self.rng.normal(size=(20,3))
        for i in range(10):
            self.assertEqual(self.fast.choose(g,i),self.slow.choose(g,i))
    def test_nominal(self):
        fast=Planner(self.fast)
        slow=Planner(self.slow)
        for j in range(30):
            x=self.rng.normal(size=(20,3))
            before,after=slow.evaluate(x,0),fast.evaluate(x,0)
            np.testing.assert_array_equal(before.pop('forecast'),after.pop('forecast'))
            self.assertEqual(before,after)
if __name__=='__main__':unittest.main()
