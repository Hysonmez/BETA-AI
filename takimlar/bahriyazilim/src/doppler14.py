"""Select a packet from a completed buffer. Never used to forecast a future measurement."""
import numpy as np
from .quality11 import ROOT,features,transform,_times

class Selector:
    def __init__(self,pack=None):
        if pack is None:
            with np.load(ROOT/'model/select14.npz',allow_pickle=False) as z:
                pack=dict(z)
        self.weights=pack
        self.gap=float(pack['gap'])
        if not (np.isfinite(self.gap) and (self.gap>=0 or self.gap==-1)):
            raise ValueError('invalid threshold')

    def choose(self,t,v,r):
        t=_times(t)
        v=np.asarray(v)
        if len(t)!=len(v):
            raise ValueError('different length')
        w=self.weights
        x=transform(features(v,r),w['scale'])
        for j in range(0,6,2):
            x=x@w['rank'+str(j)].transpose(0,2,1)+w['rank'+str(j+1)][:,None,:]
            if j!=4:
                x=np.maximum(0,x)
        pred=x[:,:,0].mean(0)
        if pred.shape!=t.shape or not np.isfinite(pred).all():
            raise ValueError('invalid ranking')
        base=int(np.linalg.norm(v[:,:2],axis=1).argmin())
        best=int(pred.argmin())
        diff=float(pred[base]-pred[best])
        return dict(slow=base,rank=best,gap=diff,select=best if self.gap>=0 and diff>self.gap else base)
