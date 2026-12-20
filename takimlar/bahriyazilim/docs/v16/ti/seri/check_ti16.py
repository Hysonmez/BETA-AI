"""Independent CPU-only tests of the numerical guard and the replay bookkeeping."""
from pathlib import Path
import unittest
import numpy as np
from verify_ti16 import m, audit_mode


class Fake:
    def __init__(self,tiled):
        self.tiled=tiled
        self.n=0
    def run(self,fetch,inputs):
        self.n+=1
        x=inputs['x'][0]
        if self.tiled:
            x=x[:,:,1:11]
        # Deliberately nonconstant. The first 10 scores get a near tie at a fixed step.
        q=np.full(30,2.,dtype='f')
        q[0]=2.001 if x[0,0,-1]>1 else 2.05
        q[10:20]=1.7
        if self.tiled:
            return [np.broadcast_to(q[None,:,None,None],(1,30,1,4))]
        return [q[None,:,None,None]]


class Case(unittest.TestCase):
    def test_branches(self):
        a=np.full(30,2.,dtype='f')
        a[0]=3.
        for mode in ('edge','possible','commit'):
            self.assertEqual(m.determine(a,10,mode)[0],0)
        a[0]=2.001
        self.assertEqual(m.determine(a,10,'edge')[0],3)
        a[0]=1.
        self.assertEqual(m.determine(a,10,'edge')[0],0)
        self.assertEqual(m.determine(a,10,'commit')[0],4)
        self.assertEqual(m.determine(a,10,'possible')[0],5)
        a[10]=1.
        self.assertEqual(m.determine(a,10,'possible')[0],0)
        a[0]=.4
        self.assertEqual(m.determine(a,10,'possible')[0],2)
        a[22]=33
        self.assertEqual(m.determine(a,10,'commit')[0],1)
        a[22]=np.nan
        with self.assertRaises(ValueError):
            m.determine(a,10,'commit')

    def test_unused_slot(self):
        a=np.full(30,2.,dtype='f')
        a[0]=1.
        a[9]=.8
        self.assertEqual(m.determine(a,10,'commit')[0],0)
        self.assertEqual(m.determine(a,9,'commit')[0],4)
        self.assertEqual(m.determine(a,1,'commit')[0],4)
        for n in (0,11):
            with self.assertRaises(ValueError):
                m.determine(a,n,'edge')

    def test_label_can_only_affect_later_requests(self):
        n=5
        rng=np.random.default_rng(17)
        g=rng.normal(size=(n,29,3)).astype('f')
        y=np.ones((n,10),dtype='f')
        dt=np.broadcast_to(np.arange(10)*.1,(n,10))
        other=y.copy()
        other[-1]=77.
        def run(values,mode):
            series=[('example',np.arange(n)*50,g,values,dt)]
            cpu,ti=Fake(False),Fake(True)
            d,_=m.replay(mode,series,cpu,ti)
            audit_mode(d,mode,values,dt)
            self.assertEqual(cpu.n,int(d['trace'][:,:,4].sum()))
            self.assertEqual(ti.n,int((d['trace'][:,:,2]>0).sum()))
            return d
        for mode in m.MODES:
            a=run(y,mode)
            b=run(other,mode)
            np.testing.assert_array_equal(a['rows'][:,:2],b['rows'][:,:2])
            np.testing.assert_array_equal(a['trace'][:,:,4:],b['trace'][:,:,4:])
            np.testing.assert_array_equal(a['marks'],b['marks'])


if __name__=='__main__':
    unittest.main()
