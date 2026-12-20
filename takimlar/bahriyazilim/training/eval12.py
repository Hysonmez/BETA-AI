"""Replay original requests plus shifted start phases. See docs/plan12.md."""
import argparse,json,math,time
from pathlib import Path
import numpy as np
from src.task import ROOT
from src.adapt12 import Adaptive,LIMIT,confirm
from src.predict09 import Candidate
from src.evaluate10 import choose,Planner

GROUPS={'prior':range(1,6),'dev':range(6,12),'reserved':range(12,14)}


def inputs(i):
    with np.load(ROOT/'data'/f'cal12-{i}.npz',allow_pickle=False) as z:
        t,h=z['t'],z['h']
    if h.shape!=(len(t),23) or not np.isfinite(h).all() or not np.isfinite(t).all() or not np.all((np.diff(t)>=.04)&(np.diff(t)<=.16)):
        raise ValueError('invalid series')
    return t,h


def compare_primary(model,i,base):
    with np.load(ROOT/'data'/f'motion11-{i}.npz',allow_pickle=False) as z:
        g,ix,y=z['g'],z['ix'],z['speed']
    ref=Planner(model)
    if len(base)!=len(ix):raise ValueError('wrong size')
    for k,h in enumerate(g):
        r=choose(ref,h)
        j=r['slot']
        b=base[k]
        if int(ix[k])!=b['origin'] or (j,r['decision'])!=(b['primary_slot'],b['primary']) or abs(y[k,j]-b['primary_actual'])>1.e-4:
            raise ValueError('primary decision changed')
        ref.cal.observe(r['estimate'],y[k,j])


def run(model,i,mode='adaptive',shift=0):
    t,h=inputs(i)
    app=Adaptive(model,mode)
    records=[]
    y=np.sqrt((h[:,21:].astype('d')**2).mean(1))
    starts=set(range(19+shift,len(t)-11,50))
    row=None
    elapsed=[]
    for k,(when,x) in enumerate(zip(t,h)):
        if k in starts:
            row=dict(trip=i,origin=k,shift=shift,primary=None,provisional=False,confirmed=False,checked=False)
        begin=time.perf_counter_ns()
        out=app.push(float(when),x,k in starts)
        elapsed.append((time.perf_counter_ns()-begin)*1e-6)
        if out['status']=='reset':raise ValueError((i,k,out))
        if row is None:continue
        start=row['origin']
        if 'primary' in out:
            ev=out['primary']
            row.update(primary=ev['decision'],primary_slot=ev['slot'])
        if out['status']=='provisional':
            if row['provisional'] or row['primary']!='temkinli' or out['target']!=k+2:
                raise ValueError('invalid proposal')
            row.update(provisional=True,slot=k-start,target=k+2,extra_ms=1000*(when-t[start]),
                       **out['signal'])
        if out['status'] in ('confirmed','cancelled'):
            if out['target']!=row['target'] or k+1!=row['target']:
                raise ValueError('confirmation used wrong sample')
            row.update(checked=True,confirmed=out['status']=='confirmed',check_rms=float(out['rms']),check_projection=out['check_projection'])
        # Scoring is strictly outside the streaming API and after the window.
        if k==start+11:
            a=start+2
            if row['primary'] is None:raise ValueError('no primary decision')
            row.update(possible=bool(min(y[a:a+10])<=LIMIT),primary_actual=float(y[a+row['primary_slot']]))
            if row['provisional']:
                if not row['checked']: raise ValueError('missing precheck')
                b=row['target']
                row.update(actual=float(y[b]),target_delay_ms=1000*(t[b]-t[a]),
                           lead_ms=1000*(t[b]-t[b-2]))
            records.append(row)
            row=None
    if not shift:
        compare_primary(model,i,records)
    return records,elapsed


def summary(rows):
    p=[r for r in rows if r['primary']=='oner']
    a=[r for r in rows if r['provisional']]
    c=[r for r in rows if r['confirmed']]
    n=lambda seq:sum(r['actual']>LIMIT for r in seq)
    wrong=sum(r['primary_actual']>LIMIT for r in p)
    possible=sum(r['possible'] for r in rows)
    return dict(n=len(rows),feasible=possible,late_targets=int(sum(r['target_delay_ms']>900.0001 for r in c)),primary=len(p),primary_wrong=wrong,
                tentative=len(a),tentative_wrong=n(a),cancelled=len(a)-len(c),
                extra=len(c),extra_wrong=n(c),combined=len(p)+len(c),wrong=wrong+n(c),
                missed=possible-(len(p)-wrong+len(c)-n(c)),
                recovered_requests=[(r['trip'],r['origin']) for r in c])


def evaluate(groups,modes,phases):
    model=Candidate()
    result={}
    latency=[]
    for group in groups:
        trials=result[group]={}
        for mode in modes:
            for shift in phases:
                rows=[]
                for trip in GROUPS[group]:
                    seq,ms=run(model,trip,mode,shift)
                    rows.extend(seq)
                    if not shift and mode=='adaptive':latency.extend(ms)
                name=f'{mode}-{shift}'
                out=trials[name]=dict(counts=summary(rows),trips={i:summary([r for r in rows if r['trip']==i]) for i in GROUPS[group]})
                if mode=='adaptive' and not shift:
                    out['rows']=rows
                print(group,name,{k:v for k,v in out['counts'].items() if k!='recovered_requests'},flush=True)
    if latency:
        print('CPU per 100 ms block p50/p95/p99/max (ms)',np.percentile(latency,[50,95,99,100]))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='+',choices=GROUPS)
    p.add_argument('--out',type=Path,default=ROOT/'run/v12.json')
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    results=evaluate(a.groups,['adaptive','static','threshold'] if a.full else ['adaptive'],[0,10,20,30,40] if a.full else [0])
    a.out.parent.mkdir(exist_ok=True,parents=True)
    a.out.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
