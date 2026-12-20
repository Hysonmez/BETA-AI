"""A stricter development-only gate experiment with two disjoint levels of folds."""
import argparse
from itertools import combinations
from pathlib import Path
import numpy as np
from src.quality11 import ROOT,features,transform
from .ranking13 import SEEDS,DEV,train,examples
from .score11 import read
from .doppler13 import predict,switches,GATES,DATA,metrics

def scores(pack,i):
    if i in pack['train']:
        raise ValueError('inner validation leakage')
    out=[]
    for ix,t,v,g,y,_ in read(i):
        z=transform(features(v,g),pack['scale'])
        avg=predict(pack,z,'rank').mean(0)
        slow=int(np.linalg.norm(v[:,:2],axis=1).argmin())
        idx=switches(avg,slow)
        if (y>=0).all():
            out.append([y[slow],*[y[j] for j in idx.values()]])
    means=np.array(out).mean(axis=0)
    return 100*(1-means[1:]/means[0])

def generate(out):
    cache={i:examples(i) for i in DEV}
    pairs=[]
    inner=[]
    for a,b in combinations(DEV,2):
        ids=[i for i in DEV if i not in (a,b)]
        x,y,_=zip(*(r for i in ids for r in cache[i]))
        n=np.array(list(map(len,y)))
        x,y=np.concatenate(x),np.concatenate(y)
        scale=np.maximum(.0001,np.sqrt(np.mean(x**2,axis=0)))
        z=transform(x,scale)
        params=[train(z,y,n,seed) for seed in SEEDS]
        pack=dict(scale=scale,train=ids,**{'rank'+str(k):np.stack(ws) for k,ws in enumerate(zip(*params))})
        pairs.append((a,b))
        inner.append([scores(pack,a),scores(pack,b)])
        print(a,b,flush=True)
    if out.exists():
        raise FileExistsError(out)
    np.savez_compressed(out,pairs=pairs,inner=inner,seeds=SEEDS,gates=GATES)

def select(inner):
    # First column represents never intervening. Ties prefer abstention.
    v=np.column_stack((np.zeros(len(inner)),inner))
    if v.shape!=(10,len(GATES)+1) or not np.isfinite(v).all():
        raise ValueError('invalid validation table')
    k=max(range(v.shape[1]),key=lambda j:(v[:,j].min(),v[:,j].mean(),j==0,j))
    return 'slow' if k==0 else f'gate{GATES[k-1]:g}'

def thresholds():
    with np.load(DATA/'inner.npz') as pack:
        pairs=pack['pairs'].tolist()
        if (pairs!=[list(p) for p in combinations(DEV,2)] or list(pack['seeds'])!=list(SEEDS)
                or list(pack['gates'])!=list(GATES)):
            raise ValueError('inner folds mismatch')
        decisions={i:select([v[1-pair.index(i)] for v,pair in zip(pack['inner'],pairs) if i in pair]) for i in DEV}
    return decisions

def nested(rows):
    decisions=thresholds()
    subset=[]
    for r in rows:
        chosen=decisions[r['trip']]
        s=dict(r)
        for field in ('choices','errors','age','bias','relative','end'):
            if s[field] is not None:
                s[field]={'slow':r[field]['slow'],'nested':r[field][chosen]}
        subset.append(s)
    return dict(chosen=decisions,total=metrics(subset,True),
                by_trip={i:metrics([r for r in subset if r['trip']==i]) for i in DEV})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'run/inner.npz')
    generate(p.parse_args().out)
