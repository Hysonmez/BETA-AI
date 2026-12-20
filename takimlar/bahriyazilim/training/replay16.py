"""Single-request O1 CPU replay. V1.4 and V1.6 use only the last 20 causal blocks."""
import argparse,hashlib,json,time,platform
from pathlib import Path
import numpy as np
import onnxruntime as ort
from .eval14 import datasets,GROUPS,check
from .extra16 import datasets as external
from .cuts16 import datasets as holdout
from src.evaluate10 import POHANG,Planner as Old,Candidate
from src.stop16 import Planner,ROOT,LIMIT
ALL=('legacy','fresh','prior','seen','mito','holdout','external')
DEADLINE=.9000001

def streams(group):
    if group=='holdout':return holdout()
    if group=='external':return external()
    if group not in GROUPS:raise ValueError(group)
    return datasets(group)

def describe(rows):
    slot,offer,mu,upper,first,value,delay,possible,time_ms=rows[:,1:].T
    yes=offer.astype(bool)
    good=value<=LIMIT
    late=delay>DEADLINE
    ok=yes & good & ~late
    poss=possible.astype(bool)
    assert not (ok & ~poss).any()
    return dict(n=len(rows),gain=float(100*(1-value.sum()/first.sum())),wait_ms=float(delay.mean()*1e3),
                opportunities=int(poss.sum()),selected_ok=int(sum(good&~late)),yes=int(sum(yes)),
                wrong=int(sum(yes&~good)),late=int(sum(yes&late)),both=int(sum(yes&late&~good)),correct=int(ok.sum()),
                yes_opp=int(sum(yes&poss)),yes_none=int(sum(yes&~poss)),no_opp=int(sum(~yes&poss)),no_none=int(sum(~yes&~poss)),
                missed_slot=int(sum(poss&~(good&~late))),high_mu=int(sum(good&~late&(mu>LIMIT))),
                margin=int(sum(good&~late&(mu<=LIMIT)&~yes)),p50_ms=float(np.percentile(time_ms,50)),
                p95_ms=float(np.percentile(time_ms,95)),max_ms=float(max(time_ms)))

def series(app,key,ix,g,y,t):
    check(ix,g,y,t)
    app.reset()
    rows=[]
    for i,index in enumerate(ix):
        if i and key not in POHANG and index-ix[i-1]!=50:app.reset()
        start=time.perf_counter_ns()
        for j in range(app.profile.cap+1):
            r=app.evaluate(g[i,j:j+20],j)
            if r['fallback']:raise RuntimeError('no fallback allowed')
            if r['state']=='selected':break
        elapsed=(time.perf_counter_ns()-start)/1.e6
        assert r['state']=='selected'
        val=float(y[i,j])
        rows.append([int(index),j,int(r['decision']=='oner'),r['estimate'],r['upper'],y[i,0],val,t[i,j],
                     np.any((y[i]<=LIMIT)&(t[i]<=DEADLINE)),elapsed])
        app.cal.observe(r['estimate'],val)
    return np.asarray(rows,dtype='d')

def run(out,methods,groups):
    out.mkdir(parents=True,exist_ok=False)
    raw={}
    stats={}
    for name in methods:
        app=Planner() if name=='stop' else Old(Candidate())
        for group in groups:
            parts=[]
            for key,ix,g,y,t in streams(group):
                part=series(app,key,ix,g,y,t)
                raw[f'{name}.{group}.{key}']=part
                parts.append(part)
            stat=describe(np.concatenate(parts))
            stats[f'{name}.{group}']=stat
            print(name,group,stat['n'],round(stat['gain'],3),stat['correct'],stat['wrong'],stat['late'],flush=True)
        np.savez_compressed(out/'trace.npz',**raw)
    meta=dict(engine='CPUExecutionProvider',machine=platform.machine(),numpy=np.__version__,
         runtime=ort.__version__,python=platform.python_version(),columns=['ix','slot','yes','mu','upper',
         'first','selected','delay','possible','compute_ms'],summary=stats,
         lock=hashlib.sha256((ROOT/'docs/v16/locked.sha256').read_bytes()).hexdigest())
    (out/'metrics.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--methods',choices=('gru','stop'),nargs='+',default=['gru','stop'])
    p.add_argument('--groups',choices=ALL,nargs='+',default=ALL)
    a=p.parse_args()
    run(a.out,a.methods,a.groups)
