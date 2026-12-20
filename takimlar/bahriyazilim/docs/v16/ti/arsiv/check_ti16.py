"""Offline archive boundary tests. No trained artifacts or hardware needed."""
import unittest
import numpy as np
from pack_ti16 import pack, unpack, SIZES
from guard_ti16 import guard, tolerance


class Archive(unittest.TestCase):
    def test_exact_tiles(self):
        rng=np.random.default_rng(16)
        for b in SIZES:
            for n in (1,b,b+1,b*2-1,b*2):
                x=rng.normal(size=(n,16,4,10)).astype('f')
                packed=pack(x,b)
                self.assertEqual(packed.shape,((n+b-1)//b,16,4*b,16))
                view=packed.reshape(-1,16,b,4,16).transpose(0,2,1,3,4).reshape(-1,16,4,16)
                np.testing.assert_array_equal(view[:n,:,:,1:11],x)
                self.assertFalse(view[n:].any())
                self.assertFalse(view[:,:,:,0].any())
                self.assertFalse(view[:,:,:,11:].any())
                results=np.full((len(packed),30,b,4),np.nan,dtype='f')
                want=rng.normal(size=(n,30)).astype('f')
                for i,row in enumerate(want):
                    results[i//b,:,i%b,1]=row
                a=unpack(results,n)
                np.testing.assert_array_equal(a,want)
                self.assertFalse(np.shares_memory(a,results))

    def test_malformed(self):
        for a in [np.zeros((0,16,4,10),'f'),np.zeros((1,16,4,11),'f'),np.full((2,16,4,10),np.inf,'f'),
                  np.zeros((1,16,4,10),'d')]:
            with self.assertRaises(ValueError):
                pack(a,32)
        for bad in (0,-1,32,65):
            with self.assertRaises(ValueError):
                unpack(np.zeros((2,30,32,4),'f'),bad)

    def test_no_oracle(self):
        raw=np.full((4,30),5.,dtype='f')
        raw[:,:2]=[[1.,1.],[1.,1.125],[1.375,1.],[1.25,1.]]
        raw[:,10:]=0.
        np.testing.assert_array_equal(guard(raw,0),[0])
        tol=tolerance(raw)
        np.testing.assert_array_equal(guard(raw,tol),[0,1,3])
        raw[:,10:]=100.
        np.testing.assert_array_equal(guard(raw,tol),[0,1,3])
        for bad in (-1,np.nan):
            with self.assertRaises(ValueError):
                guard(raw,bad)
        with self.assertRaises(ValueError):
            tolerance(np.zeros((9,30)))


if __name__=='__main__':
    unittest.main()
