"""Refit the selective archive ranker using only DMIAN 06–09. Gate selection on 10–11."""
import argparse
import json
from pathlib import Path
import numpy as np
from src.doppler14 import Selector,features,transform,ROOT
from .score11 import read
from .ranking13 import train,SEEDS
from .doppler13 import GATES

def fit():
    ids=[6,7,8,9]
    rows=[(features(v,g),y) for i in ids for _,t,v,g,y,_ in read(i) if len(y)>1 and min(y)>=0]
    x,y=zip(*rows)
    n=np.array(list(map(len,y)))
    x=np.concatenate(x)
    scale=np.maximum(1.e-4,np.sqrt(np.mean(x*x,axis=0)))
    z=transform(x,scale)
    arrays=[train(z,np.concatenate(y),n,seed) for seed in SEEDS]
    w=dict(train=ids,scale=scale,seeds=SEEDS,gap=-1.,**{'rank'+str(j):np.stack(k) for j,k in enumerate(zip(*arrays))})
    app=Selector(w)
    grid={}
    for gate in (-1.,)+GATES:
        vls=[]
        for i in (10,11):
            errors=[]
            for _,t,v,g,err,_ in read(i):
                d=app.choose(t,v,g)
                pick=d['rank'] if gate>=0 and d['gap']>gate else d['slow']
                if (err>=0).all():
                    errors.append([err[d['slow']],err[pick]])
            baseline,model=np.mean(np.asarray(errors,dtype=float),0)
            vls.append(float(100*(1-model/baseline)))
        grid[gate]=vls
    # Prevent one large voyage from overruling a loss on the other.
    w['gap']=max(grid,key=lambda k:(min(grid[k]),np.mean(grid[k]),k==-1,k))
    report=dict(training=ids,windows=len(rows),packets=len(x),validation=[10,11],grid=grid,chosen=w['gap'])
    print(report)
    (ROOT/'docs/v14/selector.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(ROOT/'model/select14.npz',**w)

def score(app):
    rows=[]
    missing=0
    for i in (12,13):
        for ix,t,v,g,err,_ in read(i):
            d=app.choose(t,v,g)
            if (err<0).any():
                missing+=1
                continue
            rows.append(dict(trip=i,id=ix,first=float(err[0]),**d,
                       **{k+'_error':float(err[d[k]]) for k in ('slow','rank','select')}))
    def summary(group):
        def col(k):
            return np.asarray([r[k] for r in group])
        slow,selected=col('slow_error'),col('select_error')
        return dict(n=len(group),first=float(col('first').mean()),slow=float(slow.mean()),select=float(selected.mean()),
                    rank=float(col('rank_error').mean()),gain=float(100*(1-selected.mean()/slow.mean())),
                    changed=int(sum(col('slow')!=col('select'))),wins=int(sum(selected<slow)),losses=int(sum(selected>slow)))
    return dict(all=summary(rows),voyages=[summary([r for r in rows if r['trip']==i]) for i in (12,13)],missing=missing,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train',action='store_true')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.train:
        fit()
    if a.out:
        data=score(Selector())
        a.out.write_text(json.dumps(data,allow_nan=False)+'\n')
        print(data['all'])
