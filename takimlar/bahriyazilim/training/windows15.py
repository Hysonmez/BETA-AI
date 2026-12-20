"""Rebuild *past only* context from local sensor caches and verify overlap with v1.4.

Usage: python -m training.windows15 path/to/previous/workspaces
No network. Only relative times and anonymous motion windows are persisted.
"""
from pathlib import Path
import json,hashlib,argparse
import numpy as np
from .mito14 import extract,angles,body_rate
from .eval14 import datasets,GROUPS
from .fit15 import DEV,series,valid,ROOT
from .eval12 import inputs
from src.final08 import POHANG,EARLY

def meta(filename):
    return {r['key']:r for r in json.loads((ROOT/'docs'/filename).read_text())}

def canoe(base,group,key):
    if group=='fresh':
        rec=meta('v14/sources.json')[key]
        raw=(base/'bahrirota-stabil-v14/lab/training-run'/f'new-{key}.raw').read_bytes()
        expect=rec['sha256']
        lines=raw.splitlines()[1:-1]
    elif key.startswith('suffix-'):
        rec=meta('suffix09.json')[key[7:]]
        raw=(base/'bahrirota-stabil-v09/STABIL/run'/f'fresh-{key[7:]}.raw').read_bytes()
        expect=rec['sha']
        lines=raw.splitlines()[1:-1]
    else:
        rec=meta('sources08.json')[key]
        raw=(base/'bahrirota-stabil-v08/STABIL/run'/f'canoe-2025-08-{key}.part').read_bytes()
        lines=raw.splitlines(keepends=True)
        if key in EARLY:lines=lines[:30001]
        if not lines[-1].endswith(b'\n'):lines.pop()
        raw=b''.join(lines)
        lines=lines[1:]
        expect=rec['sha']
    if hashlib.sha256(raw).hexdigest()!=expect:raise ValueError('source changed: '+key)
    a=np.loadtxt(lines,delimiter=',',usecols=(0,1,2,3))
    a=a[:len(a)//10*10]
    t=(a[:,0]-a[0,0])/1e6
    dt=np.diff(t,prepend=-.01)
    v=np.rad2deg(a[:,1:]).reshape(-1,10,3)
    good=(np.isfinite(a).all(1)&(dt>0)&(dt<=.04)).reshape(-1,10).all(1)
    return t[9::10],v.mean(1).astype('f'),np.sqrt((v*v).sum(-1).mean(-1)),good

def mito(raw):
    t,a=angles(raw)
    t=t-t[t>=0][0]
    n=int(t.max()//10)
    dt=np.diff(t)
    good=(dt>=1)&(dt<=4)
    r=body_rate(a,np.where(good,dt,.02)*.01)
    good&=np.isfinite(r).all(1)
    ix=(t[1:]-1)//10
    active=(ix>=0)&(ix<n)
    count=np.bincount(ix[active],minlength=n)
    ok=(count>=3)&(count<=6)
    ok[ix[active&~good]]=False
    j=active&good
    def mean(x):
        return np.bincount(ix[j],weights=x,minlength=n)/np.maximum(count,1)
    g=np.stack([mean(v) for v in r[j].T],1).astype('f')
    y=np.sqrt(mean((r[j]**2).sum(1)))
    return np.arange(n,dtype='d')*.1,g,y,ok

def continuous(base,key,group,mito_raw):
    if key in POHANG:
        with np.load(base/'bahrirota-stabil-v09/STABIL/data'/f'gyro{int(key)}.npz',allow_pickle=False) as z:
            return tuple(z[x] for x in ('t','gyro','speed','ok'))
    if group=='mito':return mito(mito_raw[key])
    if key.startswith('DMIAN-'):
        t,h=inputs(int(key[-2:]))
        return t,h[:,:15].reshape(-1,5,3).mean(1),np.sqrt((h[:,21:].astype('d')**2).mean(1)),np.ones(len(t),bool)
    return canoe(base,group,key)

def subset(t,g,y,ok,origin):
    j=np.flatnonzero(np.isin(origin,valid(t,ok)))
    end=origin[j]
    obs=g[end[:,None]+np.arange(-79,10)]
    goal=y[end[:,None]+np.arange(2,12)]
    ti=t[end[:,None]+np.arange(2,12)]
    return j,obs,goal,ti-ti[:,:1]

def create(base,out):
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    mito_raw=dict(extract(base/'bahrirota-stabil-v14/lab/mito-bundle.zip'))
    def add(group,key,ix,g,y,t,orig,**note):
        target=out/f'{group}-{key}.npz'
        if g.shape!=(len(ix),89,3) or y.shape!=t.shape or y.shape!=(len(ix),10):
            raise ValueError('dimensions')
        if not (np.isfinite(g).all() and np.isfinite(t).all() and np.isfinite(y).all()):raise ValueError('nonfinite')
        np.savez_compressed(target,ix=ix,g=g.astype('f'),y=y,dt=t)
        records.append(dict(group=group,key=key,source_count=orig,n=len(ix),excluded=orig-len(ix),**note))
    for i in DEV:
        t,g,y,ok=series(i)
        ids=np.arange(19,len(g)-11,50)
        for name,idx in [('dev',ids[ids+11<len(g)//2]),('cal',ids[ids-79>=len(g)//2])]:
            j,x,v,dt=subset(t,g,y,ok,idx)
            add(name,'dev%02d'%i,idx[j],x,v,dt,len(idx))
    for group in GROUPS:
        for key,ix,g14,y14,t14 in datasets(group):
            t,g,y,ok=continuous(base,key,group,mito_raw)
            origin=ix+191 if key in POHANG else ix
            j,x,v,dt=subset(t,g,y,ok,origin)
            if not len(j):raise ValueError('empty: '+key)
            # The existing last 29 blocks and all future labels must match.
            np.testing.assert_allclose(x[:,60:],g14[j],atol=2.e-5,rtol=1.e-5,err_msg=key)
            np.testing.assert_allclose(v,y14[j],atol=2.e-5,rtol=1.e-5,err_msg=key)
            if group!='legacy':np.testing.assert_allclose(dt,t14[j],atol=2.e-6,err_msg=key)
            ge=float(abs(x[:,60:]-g14[j]).max())
            # Preserve the exact test features, labels and timing conventions for fair replay.
            x[:,60:]=g14[j]
            add(group,key,ix[j],x,y14[j],t14[j],len(ix),max_overlap_abs=ge,
                before_start=int((origin<79).sum()),discontinuous=int((origin>=79).sum()-len(j)))
    for group in ('dev','cal')+GROUPS:
        print(group,*[sum(r[q] for r in records if r['group']==group) for q in ('source_count','n','excluded')])
    (out/'index.json').write_text(json.dumps(records,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    create(p.parse_args().base,ROOT/'data/v15')
