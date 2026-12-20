"""Evaluate POS sonar records after the frozen motion-only protocol has committed all decisions."""
from pathlib import Path
import argparse
import csv
import hashlib
import json

import numpy as np

from .quality_final import DOC, compare, csvout
from .final21 import ROOT, frozen, digest, LOCK, select, METHODS


def load(path,key):
    meta=json.loads(path.with_suffix('.json').read_text())
    if digest(path)!=meta['derived_sha256']:raise ValueError('archive changed')
    with np.load(path,allow_pickle=False) as f:
        t=f['t']
        x=f[key]
    if (len(t)!=len(x) or t.dtype!=np.int64 or len(t)<1 or (np.diff(t)<=0).any()):
        raise ValueError('sensor clock')
    return meta,t,x


def first_packet(stamps,measure,after):
    if not len(stamps) or (np.diff(stamps)<=0).any() or len(stamps)!=len(measure):
        raise ValueError('sensor sequence')
    j=np.searchsorted(stamps,after,side='right')
    idx=np.minimum(j,len(stamps)-1)
    t=stamps[idx]
    v=measure[idx]
    valid=(j<len(stamps))&np.isfinite(v)&(t>after)&(t-after<=300_000_000)
    return t,v,valid


def decision_file(motion_path,folder):
    frozen()
    for line in (DOC/'sonar-plan.sha256').read_text().splitlines():
        sha,name=line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:raise ValueError('input changed '+name)
    info,t,_=load(motion_path,'x')
    meta=json.loads((folder/'meta.json').read_text())
    if meta['protocol']!=LOCK or info['derived_sha256']!=meta['sha256']:
        raise ValueError('unmatched decisions')
    with (folder/'requests.csv').open() as fp:
        records=list(csv.DictReader(fp))
    runs,_=select(t)
    expected=[(j,i) for j,(a,b) in enumerate(runs) for i in range(a,b-299,500)]
    if expected!=[(int(v['run']),int(v['ix'])) for v in records]:
        raise ValueError('motion and sonar streams not aligned')
    index=np.array([i for j,i in expected])
    blocks=np.array([j*len(index)+k//12 for k,(j,i) in enumerate(expected)])
    slots={method:np.array([int(r[method+'_slot']) for r in records]) for method in METHODS}
    if any(np.min(x)<-1 or np.max(x)>8 for x in slots.values()):raise ValueError('unknown candidate')
    slots.update(first=np.zeros(len(index),int),wait4=np.full(len(index),4,int))
    return info,t,index,blocks,slots


def score(motion_path,folder,sonar_path,out):
    info,t,ix,blocks,slots=decision_file(motion_path,folder)
    sensor,ts,s=load(sonar_path,'value')
    if sensor['sha256']!=info['sha256']:raise ValueError('source mismatch')
    def at(j):
        # Slot j was selected after index 199+10j. Wait one complete preparation block.
        last=ix+209+10*np.maximum(0,j)
        when,v,ok=first_packet(ts,s,t[last])
        return when,v,ok&(j>=0),when<=t[last+10]
    primary=slots['cautious']
    when,v,ok,inside=at(primary)
    rows=[]
    periods=[]
    per_request=[]
    for alt in ('first','wait4',*METHODS):
        if alt=='cautious':continue
        other=slots[alt]
        wt,u,ok2,_=at(other)
        common=(primary>=0)&(other>=0)
        k=ok&ok2
        r=compare(v[k],u[k],blocks[k],count=2000)
        wait=(when[k]-wt[k])*1e-6
        rows.append(dict(control=alt,requests=len(ix),offers=int((primary>=0).sum()),common=int(common.sum()),
                         skipped=int((common&~k).sum()),**r,inside=int(inside[k].sum()),
                         same_packet=int((wait==0).sum()),over900=int((wait>900).sum()),
                         extra_ms=float(wait.mean()) if len(wait) else None,
                         extra_p95_ms=float(np.percentile(wait,95)) if len(wait) else None))
        if alt in ('first','wait4'):
            for period,mask in [('before',when<=sensor['last_before']),('after',when>=sensor['recovered_after'])]:
                use=k&mask
                periods.append(dict(control=alt,period=period,**compare(v[use],u[use],blocks[use],count=2000)))
        if alt=='first':
            for h in range(len(ix)):
                per_request.append(dict(start=int(ix[h]),slot=int(primary[h]),block=int(blocks[h]),valid=int(k[h]),
                    extra_ms=float((when[h]-wt[h])*1.e-6) if k[h] else None,
                    first=float(u[h]) if k[h] else None,chosen=float(v[h]) if k[h] else None))
    out.mkdir(parents=True,exist_ok=False)
    csvout(out/'summary.csv',rows)
    csvout(out/'periods.csv',periods)
    csvout(out/'paired.csv',per_request)
    evidence=dict(imu=info,sonar=sensor,decisions=digest(folder/'requests.csv'))
    (out/'source.json').write_text(json.dumps(evidence,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print(rows[:2])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('motion','decisions','sonar','out'):p.add_argument(name,type=Path)
    args=p.parse_args()
    score(args.motion,args.decisions,args.sonar,args.out)
