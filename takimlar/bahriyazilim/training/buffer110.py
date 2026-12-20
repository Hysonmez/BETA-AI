"""Post-capture replay on fixed 100 Hz recordings. No advance offers are counted."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from src.buffer110 import BufferedSelector, TelemetryFault, DEADLINE_NS, LIMIT_DPS
from .flow19 import continuous, ROOT

DOC = ROOT/'docs/v110/buffer'
CHECKS = ROOT/'docs/v16/predictability/blocks.npz'


def replay(ix,t,x,lag_ms=0,profile=False):
    """Replay physical order, without precomputed labels. All clocks are relative.

    The deterministic main run uses signal time + fixed availability latency.
    Optional CPU profiling also carries processing backlog between packets.
    """
    starts=set(int(i)*10+9 for i in ix)
    offset=now=0
    clock=time.perf_counter_ns
    app=BufferedSelector(clock_ns=(lambda:clock()+offset) if profile else lambda:now)
    results={}
    faults=[]
    costs=[]
    backlog=0
    for seq,(stamp,sample) in enumerate(zip(t,x)):
        now=int(stamp)+lag_ms*1_000_000
        if profile:
            now=max(now,backlog)
            begin=clock()
            offset=now-begin
        active=app.pending
        try:
            r=app.push(seq,stamp,sample,request=seq in starts)
        except TelemetryFault as exc:
            faults.append(dict(seq=seq,reason=str(exc),interrupted=active is not None))
            continue
        if r is not None:
            if r.request_seq not in starts or r.request_seq in results:
                raise ValueError('unexpected or duplicated result')
            captured=app.take(r)
            results[r.request_seq]=(r,captured)
        if profile:
            done=clock()
            backlog=done+offset
            costs.append((done-begin)*1.e-6)
    return results,faults,costs


def duration100(t,x,start):
    """Audit only. Integrate exactly 100 ms from target start, assuming piecewise constant rates."""
    end=int(t[start])+100_000_000
    if end>t[-1]:
        return None
    stop=int(np.searchsorted(t,end))
    dt=np.diff(np.r_[t[start:stop],end])/1.e8
    return float(np.sqrt(dt@np.square(x[start:stop].astype('d')).sum(1)))


def audit(key,ix,t,x,results,check):
    """Only after replay, compute reference RMS from the unmodified raw recordings."""
    v=str(int(key[-2:]))
    for origin in ix:
        seq=int(origin)*10+9
        ends=seq+np.arange(20,101,10)
        blocks=x[ends[:,None]+np.arange(-9,1)].astype('d')
        rms=np.linalg.norm(blocks,axis=(1,2))/np.sqrt(10)
        delay=t[ends]-t[ends[0]]
        available=np.flatnonzero((rms<=LIMIT_DPS)&(delay<=DEADLINE_NS))
        j0=int(available[0]) if len(available) else None
        if seq not in results:
            raise ValueError('request missing in main uninterrupted replay')
        event,window=results[seq]
        if event.request_ns!=t[seq] or event.first_end_ns!=t[ends[0]] or event.end_ns!=t[ends[event.slot]]:
            raise ValueError('wrong request or shifted target clock')
        eligible=event.rms is not None and event.target_on_time
        if (event.slot if eligible else None)!=j0:
            raise ValueError('first acceptable target mismatch')
        base=dict(voyage=key,request_block=int(origin),opportunity=int(j0 is not None),
                  matched=int(eligible),delivered=int(window is not None),
                  first_gyro_rms=float(rms[0]))
        detail=['slot','target_block','rms','delay_from_first_ms','target_from_request_ms',
                'ready_from_first_ms','ready_from_request_ms','window_span_ms','max_gap_ms',
                'weighted_start_100ms','ending_100ms','imu2','imu3','skew2_ms','skew3_ms']
        if not eligible:
            if window is not None:
                raise ValueError('window delivered without qualifying target')
            yield dict(base,**dict.fromkeys(detail))
            continue
        j=event.slot
        end=int(ends[j])
        start=end-9
        if not np.isclose(event.rms,rms[j],atol=1.e-8,rtol=0):
            raise ValueError('gyro discrepancy')
        if (window is not None)!=event.usable:
            raise ValueError('unexpected handoff')
        if window is not None and (window.start_seq!=start or
                not np.array_equal(window.stamps_ns,t[start:end+1]) or
                not np.array_equal(window.gyro,blocks[j])):
            raise ValueError('returned data mismatch')
        target=int(origin)+2+j
        if abs(check[v+'_speed'][target]-rms[j])>2.e-5:
            raise ValueError('mismatched IMU reference')
        aux=[float(check[v+'_'+k][target]) for k in ('alt','imu2','imu3','skew2','skew3')]
        values=[j,target,event.rms,delay[j]/1.e6,(event.end_ns-event.request_ns)/1.e6,
                (event.ready_ns-event.first_end_ns)/1.e6,(event.ready_ns-event.request_ns)/1.e6,
                (t[end]-t[start])/1.e6,np.diff(t[seq:end+1]).max()/1.e6,
                duration100(t,x,start),*aux]
        yield dict(base,**dict(zip(detail,values,strict=True)))


def describe(rows):
    offered=[a for a in rows if a['matched']]
    usable=[a for a in offered if a['delivered']]
    def controls(group):
        return dict(n=len(group),
                    above=sum(a['rms']>LIMIT_DPS for a in group),
                    weighted100_ok=sum(a['weighted_start_100ms'] is not None and
                                       a['weighted_start_100ms']<=LIMIT_DPS for a in group),
                    ending100_ok=sum(0<=a['ending_100ms']<=LIMIT_DPS for a in group),
                    both_aux_ok=sum(all(0<=a[k]<=LIMIT_DPS for k in ('imu2','imu3')) for a in group),
                    all_checks_ok=sum(all(a[k] is not None and 0<=a[k]<=LIMIT_DPS for k in
                                          ('weighted_start_100ms','ending_100ms','imu2','imu3'))
                                      for a in group),
                    max_abs_skew_ms=max((abs(a[k]) for a in group for k in ('skew2_ms','skew3_ms')),default=None))
    return dict(n=len(rows),potential=sum(r['opportunity'] for r in rows),
                closed=controls(offered),within_request=controls(usable),
                missed=sum(a['opportunity'] and not a['matched'] for a in rows),
                late=sum(not a['delivered'] for a in offered),
                max_target_ms=max((r['delay_from_first_ms'] for r in offered),default=None))


def generate(out=DOC,profile=False):
    rows=[]
    faults=[]
    streams=list(continuous())
    lags=(0,20,50,100)
    sensitivity=[]
    for lag in lags:
        counts=Counter()
        for key,ix,t,x in streams:
            results,issues,_=replay(ix,t,x,lag)
            if lag==0:
                faults.extend(dict(voyage=key,**fault) for fault in issues)
                with np.load(CHECKS,allow_pickle=False) as z:
                    rows.extend(audit(key,ix,t,x,results,z))
            counts.update(n=len(ix),resolved=len(results),telemetry_resets=len(issues))
            for r,window in results.values():
                if r.rms is not None:
                    counts.update(closed=1,target_on_time=int(r.target_on_time),
                                  ready_from_first=int(r.ready_ns-r.first_end_ns<=DEADLINE_NS),
                                  ready_from_request=int(window is not None))
        sensitivity.append(dict(added_latency_ms=lag,**counts))
    if len(rows)!=173:
        raise ValueError('wrong number of requests')
    sources=['src/buffer110.py','training/buffer110.py','training/flow19.py',
             'data/flow19/manifest.json','docs/v16/predictability/blocks.npz']
    meta=dict(gyro_samples=sum(len(t) for _,_,t,_ in streams),all=describe(rows),latency_scenarios=sensitivity,telemetry=faults,
              by_voyage={k:describe([r for r in rows if r['voyage']==k]) for k,*_ in streams},
              sha256={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in sources})
    out.mkdir(parents=True,exist_ok=True)
    with (out/'requests.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (out/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(meta['all'],sensitivity,faults)
    if profile:
        durations=[]
        sent=0
        for _,ix,t,x in streams:
            results,_,costs=replay(ix,t,x,profile=True)
            durations.extend(costs)
            sent+=sum(window is not None for _,window in results.values())
        print('Local CPU only, deliveries',sent,'p50/p95/max ms',np.percentile(durations,[50,95,100]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DOC)
    p.add_argument('--profile',action='store_true')
    args=p.parse_args()
    generate(args.out,args.profile)
