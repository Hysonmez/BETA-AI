"""Audit out-of-fold decisions. Reads saved decisions, no training dependency."""
import argparse,json
from pathlib import Path
import numpy as np
from src.task import ROOT
from src.quality11 import features,transform
from .score11 import read
from .folds11 import DEV,split,mask_gyro

METHODS=('first','last','slow','quiet','median','linear','without_gyro','neural')
EVIDENCE=ROOT/'docs/juri'

def layer_scores(params, offset, z):
    for j in (0,2,4):
        z=z@params[f'w{offset+j}'].T+params[f'w{offset+j+1}']
        if j!=4:
            z=np.maximum(z,0)
    if not np.isfinite(z).all():
        raise ValueError('invalid network output')
    return z[:,0]

def recompute(params,v,g):
    if (params['scale']<=0).any() or not all(np.isfinite(a).all() for a in params.values()):
        raise ValueError('invalid fold')
    z=transform(features(v,g),params['scale'])
    return dict(neural=int(layer_scores(params,0,z).argmin()),
                without_gyro=int(layer_scores(params,6,mask_gyro(z)).argmin()),
                linear=int((z@params['coef'][:-1]).argmin()))

def read_folds(folder):
    rows=[]
    checks={}
    for i in DEV:
        f=json.loads((folder/f'fold-{i}.json').read_text())
        if (f['held']!=i or f['train']!=split(i) or not np.isfinite(f['cut']) or f['cut']<0):
            raise ValueError('split')
        with np.load(folder/f'fold-{i}.npz',allow_pickle=False) as pack:
            params=dict(pack)
        if list(params['train'])!=f['train'] or float(params['cut'])!=f['cut']:
            raise ValueError('wrong weights')
        windows=list(read(i))
        if len(windows)!=len(f['choices']):
            raise ValueError('missing decisions')
        for (ix,t,v,g,y,total),prediction in zip(windows,f['choices']):
            idx=prediction['idx']
            if not (ix==prediction['ix'] and set(idx)==set(METHODS)
                    and all(type(j)==int and 0<=j<len(t) for j in idx.values())):
                raise ValueError('unpaired choices')
            computed=recompute(params,v,g)
            if any(idx[k]!=j for k,j in computed.items()):
                raise ValueError(f'fold {i} window {ix}: weights do not reproduce choices')
            speed=np.linalg.norm(v[:,:2],axis=1)
            if not (idx['first']==0 and idx['last']==len(t)-1 and idx['quiet']==g.argmin()
                    and idx['slow']==speed.argmin() and
                    idx['median']==np.linalg.norm(v[:,:2]-np.median(v[:,:2],axis=0),axis=1).argmin()):
                raise ValueError('baseline mismatch')
            if (y<0).any():
                continue
            rows.append((i, bool(np.median(speed)>f['cut']), [float(y[idx[m]]) for m in METHODS]))
        checks[i]=dict(n=sum(r[0]==i for r in rows),total=f['requests'],cut=f['cut'])
    return rows,checks

def metrics(rows,methods=METHODS):
    a=np.asarray([r[2] for r in rows])
    trips=np.asarray([r[0] for r in rows])
    groups=np.unique(trips)
    per=[a[trips==g] for g in groups]
    sums=np.stack([x.sum(axis=0) for x in per])
    means=np.stack([x.mean(axis=0) for x in per])
    rng=np.random.default_rng(1100)
    repeat=sums[rng.integers(len(per),size=(10000,len(per)))].sum(axis=1)
    out={}
    for j,k in enumerate(methods):
        base=a[:,j]
        gain=100*(1-a[:,-1].mean()/base.mean())
        ci=np.percentile(100*(1-repeat[:,-1]/repeat[:,j]),[2.5,97.5])
        out[k]=dict(mean=float(base.mean()),p95=float(np.percentile(base,95)),
            gain=float(gain),equal_trip_gain=float(100*(1-means[:,-1].mean()/means[:,j].mean())),
            ci95=ci.tolist(),trips_won=int(np.sum(means[:,-1]<means[:,j])),
            won=int((a[:,-1]<base).sum()),lost=int((a[:,-1]>base).sum()),same=int((a[:,-1]==base).sum()))
    return dict(n=len(rows),trips=len(groups),methods=out)

def audit(folder):
    rows,checks=read_folds(folder)
    total=sum(q['total'] for q in checks.values())
    trips={i:metrics([r for r in rows if r[0]==i])['methods'] for i in DEV}
    return dict(by_trip=trips,inputs=checks,excluded=total-len(rows),all=metrics(rows),
                low=metrics([r for r in rows if not r[1]]),high=metrics([r for r in rows if r[1]]))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folds',type=Path,default=EVIDENCE/'folds11')
    args=p.parse_args()
    data=audit(args.folds)
    (ROOT/'run').mkdir(exist_ok=True)
    (ROOT/'run/oof11.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for group in ('all','low','high'):
        z=data[group]
        print(group,z['n'],z['trips'])
        for name,r in z['methods'].items():
            print(name,round(r['mean'],5),round(r['gain'],2),round(r['equal_trip_gain'],2),
                [round(m,2) for m in r['ci95']],r['trips_won'],r['won'],r['lost'],r['same'])
    print('excluded',data['excluded'])
    for i,tr in data['by_trip'].items():
        print(i,data['inputs'][i]['n'],[round(tr[k]['gain'],1) for k in ('first','slow','linear','without_gyro')])
