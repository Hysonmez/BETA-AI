"""Score frozen STABIL V2.1 against the first subsequent DMIAN Doppler packet."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from . import benefit16 as previous
from .check21 import PROFILES, records, verify, ROOT

DOC=ROOT/'docs/final21/quality'
PRIMARY='cautious'
LABELS=(PRIMARY,'cautious_fixed','adaptive','fixed','v20')
TRIPS=previous.TRIPS

def locked():
    replay=ROOT/'docs/v21/replay'
    verify(replay)
    for line in (DOC/'plan.sha256').read_text().splitlines():
        sha,name=line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:raise ValueError('input changed '+name)
    data={}
    target=[]
    for trip in TRIPS:
        ix,_,rms=previous.load_motion(trip)
        target.extend([(f'DMIAN-{trip:02d}',int(index),r) for index,r in zip(ix,rms)])
    for profile in PROFILES:
        subset=[r for r in records(replay/profile) if r['group'] in ('prior','seen')]
        if len(subset)!=len(target):raise ValueError('coverage')
        for row,(name,index,rms) in zip(subset,target):
            if row['key']!=name or int(row['ix'])!=index:raise ValueError('motion alignment')
            np.testing.assert_allclose(float(row['truth']),rms[int(row['slot'])],atol=3e-5)
        data[profile]=tuple(np.array([int(r[field]) for r in subset]) for field in ('slot','yes'))
        if profile==PRIMARY:
            data['v20']=tuple(np.array([int(r[field]) for r in subset]) for field in ('old_slot','old_yes'))
    return data

def compare(a,b,cluster,count=5000,seed=21041):
    """Resample clusters with paired measurements. Preserve natural request weights."""
    a,b,cluster=map(np.asarray,(a,b,cluster))
    if a.ndim!=1 or a.shape!=b.shape or a.shape!=cluster.shape or not np.isfinite((a,b)).all():
        raise ValueError('unpaired or non-finite')
    if not len(a):
        return dict(n=0)
    unique,ids=np.unique(cluster,return_inverse=True)
    out=dict(n=len(a),clusters=len(unique),policy=float(a.mean()),comparator=float(b.mean()),
             gain_percent=None if not b.sum() else float(100*(1-a.sum()/b.sum())),
             lower=None,upper=None,better=int((a<b).sum()),same=int((a==b).sum()),worse=int((a>b).sum()))
    if len(unique)>1:
        draw=np.random.default_rng(seed).integers(0,len(unique),(count,len(unique)))
        den=np.bincount(ids,weights=b)[draw].sum(1)
        num=np.bincount(ids,weights=a)[draw].sum(1)
        k=den>0
        if k.all():
            lo,hi=np.percentile(100*(1-num/den),[2.5,97.5])
            out.update(lower=float(lo),upper=float(hi))
    return out

def packet(d,slots,gap=.3,offset=0):
    i=np.arange(len(slots))
    if np.any((slots<0)|(slots>8)):raise ValueError('unknown slot')
    when=d['packet'][i,slots]
    err=d['error'][i,slots,previous.CLOCK_MS.index(offset)]
    trigger=d['ends'][i,slots+1]
    lag=when-trigger
    valid=(lag>0)&(lag<=gap)&(err>=0)
    return dict(when=when,valid=valid,trigger=trigger,err=err,inside=when<=d['ends'][i,slots+2])

def avg(x):
    return None if not len(x) else float(np.mean(x))

def pair(d,slots,base,ix,gap=.3,offset=0):
    a=packet(d,slots,gap,offset)
    b=packet(d,base,gap,offset)
    ok=ix&a['valid']&b['valid']
    r=compare(a['err'][ok],b['err'][ok],d['trip'][ok])
    wait=a['when'][ok]-b['when'][ok]
    return dict(cohort=int(ix.sum()),missing=int((ix&~ok).sum()),**r,
        preparation_delta_ms=avg(1000*(a['trigger'][ok]-b['trigger'][ok])),
        extra_ms=avg(1000*wait),extra_p95_ms=None if not len(wait) else float(np.percentile(wait*1000,95)),
        extra_over_900ms=int((wait>.9000001).sum()),target_block=int(a['inside'][ok].sum()),
        same_packet=int((wait==0).sum()))

def csvout(p,rows):
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,columns,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def run(out):
    choices=locked()
    d=previous.read_matrix(previous.DOC/'forward.npz')
    trip=d['trip']
    cohorts={'all':np.ones(len(trip),bool),'01-05':trip<=5,'12-13':trip>=12,
             **{str(i):trip==i for i in TRIPS}}
    rows=[]
    sensitivity=[]
    raw=[dict(trip=int(trip[i]),order=int(d['row'][i])) for i in range(len(trip))]
    bases={'first':np.zeros(len(trip),int),'wait4':np.full(len(trip),4,int)}
    for name,slots in {**bases,**{k:v[0] for k,v in choices.items()}}.items():
        value=packet(d,slots)
        for i,r in enumerate(raw):
            if name in choices:r[name+'_offer']=int(choices[name][1][i])
            for k,x in dict(slot=slots,when=value['when'],err=value['err'],valid=value['valid']).items():
                r[name+'_'+k]=x[i].item()
    for profile in LABELS:
        slots,yes=choices[profile]
        for name,base in bases.items():
            for tag,group in cohorts.items():
                for subset,idx in [('offers',group&(yes==1)),('all_times',group)]:
                    spec=dict(profile=profile,control=name,group=tag,subset=subset)
                    rows.append(dict(**spec,**pair(d,slots,base,idx)))
                    if subset=='offers' and profile==PRIMARY and name=='first' and tag=='all':
                        for gap,offset in [(g,0) for g in (100,200,300,400)]+[(300,v) for v in (-100,-50,50,100)]:
                            sensitivity.append(dict(gap_ms=gap,reference_offset_ms=offset,
                                                     **pair(d,slots,base,idx,gap/1000,offset)))
    # Only compare different policies on common requests using both offers.
    common=[]
    slots,yes=choices[PRIMARY]
    for alt in LABELS[1:]:
        other,off=choices[alt]
        common.append(dict(control=alt,**pair(d,slots,other,(yes==1)&(off==1))))
    out.mkdir(parents=True,exist_ok=False)
    for name,table in [('doppler',rows),('sensitivity',sensitivity),('common',common),('paired',raw)]:
        csvout(out/(name+'.csv'),table)
    print(rows[0])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    run(p.parse_args().out)
