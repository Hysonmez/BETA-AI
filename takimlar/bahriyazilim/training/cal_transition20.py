"""Fit a constrained reliability pool on reserved development tails only."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from src.refine110 import ROOT, session
from .fit_transition20 import segments, ends

def collect(dm,c,folder):
    engines=[session((folder/'transition.onnx').read_bytes()),
             session((ROOT/'model/v19/fast/hf.onnx').read_bytes()),
             session((ROOT/'model/v110/refine/six.onnx').read_bytes())]
    rows=[]; names=[]
    for k,(name,t,h) in enumerate(segments(dm,c,'cal')):
        names.append(name)
        q=ends(t,h)
        v=np.sqrt(np.convolve(np.square(h[:,:3].astype('d')).sum(1),np.ones(10)/10,'valid'))
        b=v[q[:,None]+np.arange(-200,0,10)]
        eligible=(np.median(b,axis=1)>=3)&(b[:,-1]<=6.)
        for f in np.array_split(q[eligible],int(eligible.sum())//256+1):
            if not len(f):continue
            history=h[f[:,None]+np.arange(-200,0)]
            z=[np.vstack([e.run(None,{'raw':np.ascontiguousarray(u[None])})[0] for u in h0]) for e,h0 in
                zip(engines,(history,history[:,-80:,:3],history))]
            rows.append(np.c_[np.full(len(f),k),f,v[f+10],*z])
    a=np.concatenate(rows)
    assert a.shape[1]==13 and np.isfinite(a).all()
    return a,names

def main():
    p=argparse.ArgumentParser()
    for k in ('dm','canoe','folder'):p.add_argument(k,type=Path)
    a=p.parse_args()
    d,names=collect(a.dm,a.canoe,a.folder)
    np.savez(a.folder/'pool.npz',a=d,names=names)
    for i,n in enumerate(names):
        g=d[d[:,0]==i]
        print(n,len(g),sum(g[:,2]<=1.5))
    for p in [d[:,5],d[:,9],d[:,12],d[:,[5,9,12]].mean(1)]:
        print('brier',np.mean((p-(d[:,2]<=1.5))**2))
        for t in [.45,.55,.65,.7,.75,.8,.85,.90,.95]:
            g=d[p>=t]; print(t,len(g),sum(g[:,2]<=1.5),len(set(zip(g[:,0],g[:,1]//100))))
if __name__=='__main__':main()
