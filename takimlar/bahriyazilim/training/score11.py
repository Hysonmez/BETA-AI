"""Strict paired scoring. No reference values used in ranking or filtering inputs."""
from pathlib import Path
import json, argparse
import numpy as np
from src.task import ROOT
from src.quality11 import DEADLINE, Scorer, features, transform, pack
from .baselines10 import bootstrap_indices

GROUPS={'prior':[1,2,3,4,5],'dev':[10,11],'confirm':[12,13]}

def read(i):
    with np.load(ROOT/'data'/f'packets11-{i}.npz',allow_pickle=False) as z:
        d=dict(z)
    if (len(d['lengths'])!=len(d['ix']) or not np.all(np.diff(d['ix'])>0) or
            sum(d['lengths'])!=len(d['t']) or not np.isfinite(d['error']).all()):
        raise ValueError('bad cut')
    j=0
    for ix,n in zip(d['ix'],d['lengths']):
        sl=slice(j,j+n)
        yield int(ix),d['t'][sl],d['velocity'][sl],d['rms'][sl],d['error'][sl],int(d['total'])
        j+=n

def choices(t,v,r,net,sim=None):
    x=features(v,r)
    z=transform(x,net.cfg['scale'])
    score=net.scores(x)
    idx=dict(first=0,last=len(t)-1,quiet=int(r.argmin()),
             slow=int(np.linalg.norm(v[:,:2],axis=1).argmin()),
             median=int(np.linalg.norm(v[:,:2]-np.median(v[:,:2],axis=0),axis=1).argmin()),
             linear=int((z@net.cfg['linear'][:-1]).argmin()),neural=int(score.argmin()))
    if sim:
        for k,arr in sim.items():
            idx[k]=int(arr[:len(t)].argmin())
    return idx,score

def collect(ids,net,sim=None):
    rows=[]
    stats={}
    probes=[]
    for i in ids:
        used=missing=0
        total=0
        for ix,t,v,r,y,total in read(i):
            ext={k:arr[len(probes)] for k,arr in (sim or {}).items()}
            idx,scores=choices(t,v,r,net,ext)
            used+=1
            probes.append(dict(i=i,ix=ix,n=len(y),score=scores.tolist(),index=idx))
            if (y<0).any():
                missing+=1
                continue
            rows.append(dict(i=i,ix=ix,n=len(y),err={k:float(y[j]) for k,j in idx.items()},
                             age={k:float(DEADLINE-t[j]) for k,j in idx.items()}))
        stats[i]=dict(requests=total,missing_input=total-used,partial_reference=missing,scored=used-missing)
    return stats,rows,probes

def summary(rows):
    a=np.array([r['err']['first'] for r in rows])
    trip_ids=sorted({r['i'] for r in rows})
    samples=np.hstack(list(bootstrap_indices([sum(r['i']==i for r in rows) for i in trip_ids],block=5)))
    neural=np.array([r['err']['neural'] for r in rows])
    out={}
    for k in rows[0]['err']:
        b=np.array([r['err'][k] for r in rows])
        ci=np.percentile(100*(1-neural[samples].mean(1)/b[samples].mean(1)),[2.5,97.5])
        out[k]=dict(mean=float(b.mean()),median=float(np.median(b)),p95=float(np.percentile(b,95)),
                    age_ms=float(np.mean([r['age'][k] for r in rows])*1000),
                    gain=100*float(1-b.mean()/a.mean()),better=int(sum(b<a)),worse=int(sum(b>a)),
                    tie=int(sum(b==a)),neural_gain=100*float(1-neural.mean()/b.mean()),
                    neural_ci95=ci.tolist())
    return dict(n=len(a),methods=out)

def report(group,net,emulate=False):
    sim={}
    if emulate:
        for b in (8,16):
            sim[f'tidl{b}']=np.load(ROOT/'run'/f'sim{b}-{group}.npy',allow_pickle=False)
    stats,rows,probes=collect(GROUPS[group],net,sim)
    result=dict(source=net.engine,requests=stats,all=summary(rows),
                trips={i:summary([r for r in rows if r['i']==i]) for i in stats})
    for k,m in sim.items():
        if m.shape!=(len(probes),16) or not np.isfinite(m).all():
            raise ValueError('TI simulation output')
        diff=np.concatenate([np.abs(m[j,:p['n']]-p['score']) for j,p in enumerate(probes)])
        result[k]=dict(n=len(probes),mae=float(diff.mean()),worst=float(diff.max()),
                       flips=sum(p['index'][k]!=p['index']['neural'] for p in probes))
    return result,probes

def tensors(group):
    scale=np.load(ROOT/'model/quality11.npz',allow_pickle=False)['scale']
    return np.stack([pack(transform(features(v,r),scale))[0]
                     for i in GROUPS[group] for ix,t,v,r,y,total in read(i)])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=GROUPS)
    p.add_argument('--emulate',action='store_true')
    p.add_argument('--engine',choices=['cpu','tidl8','tidl16'],default='cpu')
    p.add_argument('--out',type=Path,default=ROOT/'run')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    result,probes=report(a.group,Scorer(a.engine),a.emulate)
    prefix=f'quality11-{a.group}-{a.engine}'
    for label,data in [('',result),('-probes',probes)]:
        (a.out/(prefix+label+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(result['requests'])
    for split,v in list(result['trips'].items())+[('all',result['all'])]:
        print(split,v['n'],{k:round(m['gain'],2) for k,m in v['methods'].items()})
    print('neural vs first', result['all']['methods']['first']['neural_ci95'])
