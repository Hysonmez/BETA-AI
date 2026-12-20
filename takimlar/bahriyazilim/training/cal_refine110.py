"""Threshold selection using only predeclared calibration data."""
import argparse
from pathlib import Path
import json,hashlib
import numpy as np
from src.refine110 import DOC,MODEL,ROOT,accept,session
from .fit_refine110 import segments


def prepare(dm,follow):
    data={}
    net=session((MODEL/'six.onnx').read_bytes())
    for family,key,h in segments(dm,follow,'cal'):
        ends=np.arange(200,len(h)-19,10)
        z=[]
        for q in np.array_split(ends,(len(ends)+511)//512):
            x=h[q[:,None]+np.arange(-200,0)]
            z.append(net.run(None,{'raw':x})[0])
        scores=np.concatenate(z)
        y=np.sqrt(np.square(h[ends[:,None]+np.arange(10,20),:3].astype('d')).sum(2).mean(1))
        data[key]=(family,scores,y)
    return data


def counts(data,p,bound):
    totals={s:dict(n=0,yes=0,wrong=0,distinct=0,errors=0) for s in ('all','rough','mild','canoe')}
    for key,(family,z,y) in data.items():
        calls=accept(*z.T,p,bound)
        grid=np.lib.stride_tricks.sliding_window_view(calls,9)
        rows=np.flatnonzero(grid.any(1))
        hits=rows+grid[rows].argmax(1)
        unique=np.unique(hits)
        for s in ('all',family):
            r=totals[s]
            r['n']+=len(grid)
            r['yes']+=len(hits)
            r['wrong']+=int((y[hits]>1.5).sum())
            r['distinct']+=len(unique)
            r['errors']+=int((y[unique]>1.5).sum())
    ok=totals['rough']['distinct']>=5 and all(totals[s]['wrong']<=rate*totals[s]['yes']
           for s,rate in zip(('all','rough','mild','canoe'),(.03,.10,.05,.05)))
    return dict(p=p,bound=bound,valid=ok,**totals)


def choose(dm,follow):
    data=prepare(dm,follow)
    grid=[counts(data,k/100,b) for k in range(50,100) for b in (True,False)]
    good=[r for r in grid if r['valid']]
    def rank(r):
        a,b=r['rough'],r['all']
        return a['distinct']-a['errors'],b['yes']-b['wrong'],-b['wrong'],r['p'],r['bound']
    fixed=counts(data,.9,True)
    chosen=max(good,key=rank) if good else fixed
    print('eligible',len(good),'choice',chosen,'fixed',fixed)
    sha=hashlib.sha256((MODEL/'six.onnx').read_bytes()).hexdigest()
    policy=dict(p=chosen['p'],bound=chosen['bound'],sha256=sha)
    (MODEL/'policy.json').write_text(json.dumps(policy,indent=2)+'\n')
    (DOC/'calibration.json').write_text(json.dumps(dict(choice=chosen,grid=grid),indent=2)+'\n')
    files=[DOC/'plan.md',MODEL/'six.onnx',MODEL/'policy.json',DOC/'calibration.json',
           ROOT/'src/refine110.py',ROOT/'training/fit_refine110.py',ROOT/'training/cal_refine110.py']
    (DOC/'locked.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(ROOT))+'\n' for f in files))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dm',type=Path)
    p.add_argument('follow',type=Path)
    args=p.parse_args()
    choose(args.dm,args.follow)
