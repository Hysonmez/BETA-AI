"""Post-capture rolling replay. Only data/flow19 IMU1 readings and relative clocks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from src.window110 import RollingSelector, TelemetryFault, DEADLINE_NS, DURATION_NS, LIMIT_DPS
from .flow19 import ROOT, continuous

DOC=ROOT/'docs/v110/window'
MS=1_000_000


def replay(ix,t,x,lag_ms=0,handoff_ms=0,profile=False):
    """No sleeps. Profile carries local serial execution backlog to the next arrival."""
    if not 0<=lag_ms<=100 or not 0<=handoff_ms:
        raise ValueError('bad arrival or handoff latency')
    requests=set(int(i)*10+9 for i in ix)
    now=offset=backlog=0
    clock=time.perf_counter_ns
    app=RollingSelector(clock_ns=(lambda:clock()+offset) if profile else lambda:now)
    rows={}
    faults=[]
    costs=[]
    for seq,(stamp,sample) in enumerate(zip(t,x)):
        now=max(int(stamp)+lag_ms*MS,backlog)
        if profile:
            begin=clock()
            offset=now-begin
        active=app.pending
        try:
            result=app.push(seq,stamp,sample,request=seq in requests)
        except TelemetryFault as exc:
            faults.append(dict(seq=seq,reason=str(exc),interrupted=active is not None))
            result=None
        wait=0
        if result is not None:
            if result.request_seq in rows or result.request_seq not in requests:
                raise ValueError('duplicated or unknown request')
            cut=None
            if result.usable:
                wait=handoff_ms*MS
                offset+=wait
                now+=wait
                cut=app.take(result)
            rows[result.request_seq]=(result,cut,app.last_clock_ns)
        if profile:
            done=clock()
            costs.append((done-begin)*1.e-6)
            backlog=done+offset
        elif wait:
            backlog=now
    return rows,faults,costs


def reference(t,x,seq):
    """Independent retrospective integration, called only after the online replay."""
    times=t[seq:seq+101]-t[seq]
    powers=np.square(x[seq:seq+101].astype('d')).sum(axis=1)
    if len(times)!=101 or times[-1]<=DEADLINE_NS:
        raise ValueError('incomplete request audit')
    end=np.arange(20,len(times))
    end=end[times[end]<=DEADLINE_NS]
    rms=np.sqrt(powers[end[:,None]+np.arange(-9,1)].mean(axis=1))
    fixed=bool(np.any((end%10==0)&(rms<=LIMIT_DPS)))
    eligible=times[end]-DURATION_NS>=times[11]
    end,rms=end[eligible],rms[eligible]
    left=times[end]-DURATION_NS
    # Intersect every completed reading interval with each candidate interval.
    dt=np.maximum(0,np.minimum(times[1:],times[end,None])-np.maximum(times[:-1],left[:,None]))
    if (dt[:,:11]!=0).any() or not np.all(dt.sum(1)==DURATION_NS):
        raise ValueError('missing duration or preparation leakage')
    weighted=np.sqrt((dt*powers[None,:-1]).sum(axis=1)/DURATION_NS)
    a=rms<=LIMIT_DPS
    b=weighted<=LIMIT_DPS
    both=np.flatnonzero(a&b)
    meta=dict(fixed_10=int(fixed),rolling_10=int(a.any()),rolling_time=int(b.any()),
              eligible_ends=int(len(end)),dual_ends=len(both))
    if not len(both):
        return meta,None
    j=both[0]
    return meta,(int(seq+end[j]),float(rms[j]),float(weighted[j]),int(j+1))


def trace(key,ix,t,x,decisions,verify=False):
    for i in ix:
        seq=int(i)*10+9
        r,w,clock=decisions.get(seq,(None,None,None))
        row=dict(voyage=key,request_block=int(i),delivered=int(w is not None),
                 checked=r.checked if r else 0)
        if verify:
            extra,first=reference(t,x,seq)
            if r is None or (w is None)!=(first is None):
                raise ValueError('missed or unexpected first delivery')
            if first is not None:
                end,a,b,n=first
                if end!=r.end_seq or n!=r.checked or abs(a-r.rms10)>1.e-8 or abs(b-r.weighted)>1.e-8:
                    raise ValueError('first or dual motion mismatch')
            elif extra['eligible_ends']!=r.checked:
                raise ValueError('skipped candidate')
            row.update(extra)
        columns=('end_offset','rms10','rms100','target_wait_ms','ready_wait_ms','handoff_wait_ms',
                 'duration_ms','last_10_span_ms','hold_count','anchor_age_ms','max_gap_ms')
        if w is None:
            yield dict(row,**dict.fromkeys(columns))
            continue
        end=r.end_seq
        start=w.start_seq
        if (w.duration_ns!=DURATION_NS or w.begin_ns<t[seq+11] or start<seq+11 or
                r.request_ns!=t[seq] or r.end_ns!=t[end] or
                not r.end_ns<=r.ready_ns<=clock<=r.request_ns+DEADLINE_NS or
                not np.array_equal(w.stamps_ns,t[start:end+1]) or
                not np.array_equal(w.gyro,x[start:end+1])):
            raise ValueError('payload or timing mismatch')
        anchor=int(t.searchsorted(w.begin_ns,side='right')-1)
        values=(end-seq,r.rms10,r.weighted,(r.end_ns-r.request_ns)/MS,
                (r.ready_ns-r.request_ns)/MS,(clock-r.request_ns)/MS,w.duration_ns/MS,
                (t[end]-t[end-9])/MS,end-anchor,(w.begin_ns-t[anchor])/MS,
                np.diff(t[seq:end+1]).max()/MS)
        yield dict(row,**dict(zip(columns,values,strict=True)))


def summarize(rows):
    hits=[r for r in rows if r['delivered']]
    return dict(requests=len(rows),delivered=len(hits),checked=sum(r['checked'] for r in rows),
                max_wait_ms=max((r['handoff_wait_ms'] for r in hits),default=None),
                durations_ms=sorted(set(r['duration_ms'] for r in hits)))


def run(streams,lag_ms=0,handoff_ms=0,profile=False):
    verify=not (profile or lag_ms or handoff_ms)
    rows=[]
    faults=[]
    durations=[]
    for key,ix,t,x in streams:
        decisions,issues,costs=replay(ix,t,x,lag_ms,handoff_ms,profile)
        faults.extend(dict(voyage=key,**f) for f in issues)
        durations.extend(costs)
        rows.extend(trace(key,ix,t,x,decisions,verify))
    d=dict(**summarize(rows),lag_ms=lag_ms,handoff_ms=handoff_ms,profiled=profile,
           samples=sum(len(t) for _,_,t,_ in streams),faults=faults,
           voyages={k:summarize([r for r in rows if r['voyage']==k]) for k,*_ in streams})
    if durations:
        d['cpu_ms_per_packet']=dict(zip(('p50','p95','max'),np.percentile(durations,[50,95,100])))
    if verify:
        d['audit']={c:sum(r[c] for r in rows)
                    for c in ('fixed_10','rolling_10','rolling_time','eligible_ends','dual_ends')}
        d['audit']['fixed_only']=[[r['voyage'],r['request_block']] for r in rows
                                  if r['fixed_10'] and not r['delivered']]
        d['audit']['rolling_only']=[[r['voyage'],r['request_block']] for r in rows
                                    if not r['fixed_10'] and r['delivered']]
        d['fixed_extra_latency_ms']={str(ms):sum(r['delivered'] and r['handoff_wait_ms']+ms<=900
                                                  for r in rows) for ms in (0,20,50,100)}
    return rows,d


def write(out,name,rows,summary):
    with (out/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (out/(name+'.json')).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(name,{k:v for k,v in summary.items() if k not in ('voyages','sha256')})


def generate(out=DOC,profile=False,lag_ms=0,handoff_ms=0):
    streams=list(continuous())
    sources=['src/buffer110.py','src/window110.py','training/flow19.py',
             'training/window110.py','data/flow19/manifest.json']
    hashes={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in sources}
    out.mkdir(parents=True,exist_ok=True)
    baseline,d=run(streams)
    write(out,'summary',baseline,dict(d,sha256=hashes))
    if profile or lag_ms or handoff_ms:
        rows,metrics=run(streams,lag_ms,handoff_ms,profile)
        for a,b in zip(baseline,rows,strict=True):
            if b['delivered'] and a['end_offset']!=b['end_offset']:
                raise ValueError('noncausal timing change')
        write(out,'profile' if profile else 'offset',rows,dict(metrics,sha256=hashes))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DOC)
    p.add_argument('--profile',action='store_true',help='account for serial CPU processing time')
    p.add_argument('--lag-ms',type=int,default=0,help='constant packet delay, from 0 through 100')
    p.add_argument('--handoff-ms',type=int,default=0,help='additional delay before take()')
    args=p.parse_args()
    generate(args.out,args.profile,args.lag_ms,args.handoff_ms)
