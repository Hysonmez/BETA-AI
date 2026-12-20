"""Regenerate de-identified CANOE series and score-only reference summaries."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from src.task import ROOT
from . import buffers11
from .score11 import read

def canoe(folder,entry,out):
    key=entry['key']
    raw=(folder/f"{key}-{entry['offset']}.raw").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=entry['sha']:
        raise ValueError('CANOE source mismatch')
    a=np.loadtxt(raw.splitlines()[1:-1],delimiter=',',usecols=(0,1,2,3))
    a=a[:len(a)//10*10]
    t=(a[:,0]-a[0,0])/1e6
    x=np.rad2deg(a[:,1:]).reshape(-1,10,3)
    g=x.mean(1).astype('f')
    y=np.sqrt((x**2).sum(-1).mean(-1)).astype('f')
    dt=np.diff(t,prepend=-.01)
    valid=((dt>0)&(dt<=.04)).reshape(-1,10).all(1)
    with np.load(ROOT/'data'/f'blind10-{key}.npz') as z:
        ix=z['ix']
        np.testing.assert_allclose(z['g'],g[ix[:,None]+np.arange(-19,10)])
        np.testing.assert_allclose(z['speed'],y[ix[:,None]+np.arange(2,12)])
    np.savez_compressed(out/f'canoe-{key}.npz',g=g,y=y,t=t[9::10],valid=valid)

def refs(i,out):
    gt=buffers11.source(i,'ground_truth')
    epoch=buffers11.source(i,'imu1')[0,-1]+2.
    def ref(t):
        k=np.searchsorted(gt[:,-1],t)
        j=k.clip(1,len(gt)-1)
        dt=gt[j,-1]-gt[j-1,-1]
        frac=(t-gt[j-1,-1])/dt
        return gt[j-1,:2]+frac[:,None]*(gt[j,:2]-gt[j-1,:2]),dt,(k>0)&(k<len(gt))&(dt<=.2)
    rows=[]
    for ix,t,v,g,y,_ in read(i):
        origin=epoch+ix*5.
        r,dt,ok=ref(origin+t)
        end,_,last=ref(np.array([origin+.9]))
        np.testing.assert_allclose(y,np.where(ok,np.linalg.norm(v[:,:2]-r,axis=1),-1),atol=1e-6)
        final=np.linalg.norm(v[:,:2]-end,axis=1) if last[0] else np.full(len(t),-1.)
        rows.append(np.column_stack((np.linalg.norm(r,axis=1),dt,final)))
    np.savez_compressed(out/f'ref-{i}.npz',metrics=np.concatenate(rows))

def run(folder,out):
    out.mkdir(parents=True)
    for entry in json.loads((ROOT/'docs/sources10.json').read_text()):
        canoe(folder,entry,out)
    for i in range(1,14):
        refs(i,out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--canoe',type=Path,default=ROOT/'run')
    p.add_argument('--out',type=Path,default=ROOT/'run/source13')
    a=p.parse_args()
    run(a.canoe,a.out)
