"""Observe two CPU policies on identical ICM-20948 samples with no actuation."""
import argparse,json,time,resource,math
from collections import deque
from pathlib import Path
import numpy as np
from src.icm import Icm20948
from src.live import Guard,Fusion
from src.stop16 import Planner as New
from src.mission10 import Planner as Old
from src.predict09 import Candidate
from .live13 import quantiles,load_snapshot

def policies():
    return {'gru':Old(Candidate()),'stop':New()}

def events(samples,apps):
    guard=Guard()
    cal=[]
    block=[]
    fusion=None
    pending={}
    n=0
    for t,raw,spi_ms,read_start,skipped in samples:
        v=np.asarray(raw,dtype=float)
        err='invalid' if v.shape!=(6,) or not np.isfinite(t) else guard.push(t,v)
        if not err and fusion is None:
            cal.append(v.copy())
            if len(cal)<200:continue
            try:
                fusion=Fusion(cal,.5)
                yield dict(t=t,status='calibrated',samples=len(cal))
                continue
            except RuntimeError:err='calibration'
        if err:
            for p in apps.values():p.reset()
            guard=Guard()
            cal.clear()
            block.clear()
            fusion=None
            yield dict(t=t,status='reset',reason=err,interrupted=list(pending))
            pending.clear()
            continue
        block.append(((v[3:]-fusion.bias)*fusion.rot,read_start,skipped))
        if len(block)<10:continue
        a=np.asarray([w[0] for w in block])
        g=a.mean(0)
        rms=float(np.sqrt((a*a).sum(1).mean()))
        i=next(iter(apps.values())).counter
        assert all(p.counter==i for p in apps.values())
        record=dict(t=t,index=i,status='block',rms=rms,gyro=g.tolist(),
                    skipped=sum(x[2] for x in block),spi_ms=spi_ms,actions={},feedback={})
        first=block[0][1]
        block.clear()
        # Alternate execution order for each five-second task.
        keys=list(apps)
        if (i//50)%2:keys.reverse()
        for key in keys:
            app=apps[key]
            if key in pending and pending[key]['due']==i:
                event=pending.pop(key)
                event.update(actual=rms,valid=rms<=1.5)
                record['feedback'][key]=event
            ts=time.perf_counter_ns()
            r=app.push(float(t),g,rms)
            now=time.perf_counter_ns()
            if r['state']=='reset':
                raise RuntimeError('unexpected block discontinuity')
            if r['state']=='selected':
                if r.get('fallback'):raise RuntimeError('inference failure')
                ticket=dict(due=i+2,request=int(i-r['slot']),slot=r['slot'],
                        mu=r['estimate'],upper=r['upper'],yes=r['decision']=='oner')
                if key in pending:raise RuntimeError('overlapping decision')
                pending[key]=ticket.copy()
                record['actions'][key]=dict(ticket,compute_ms=(now-ts)*1e-6,
                    last_ms=(now-read_start)*1e-6,first_ms=(now-first)*1e-6)
        record['total_ms']=(time.perf_counter_ns()-read_start)*1.e-6
        n+=1
        yield record

def read(imu,seconds,counts):
    start=time.perf_counter_ns()
    i=0
    while i<seconds*100:
        time.sleep(max(0,(start+i*10000000-time.perf_counter_ns())/1e9))
        before=time.perf_counter_ns()
        v=imu.olcum()
        after=time.perf_counter_ns()
        delta=max(0,(after-start)//10000000-i)
        counts['samples']+=1
        counts['missed_ticks']+=delta
        yield (after-start)/1e9,v,(after-before)*1e-6,before,delta
        i+=1+delta

def summary(rows,meta):
    ret=dict(meta)
    pairs=[]
    for key in ('gru','stop'):
        act=[r['actions'][key] for r in rows if key in r.get('actions',{})]
        feedback=[r['feedback'][key] for r in rows if key in r.get('feedback',{})]
        yes=[f for f in feedback if f['yes']]
        ret[key]=dict(selected=len(act),confirmed=len(feedback),approved=sum(d['yes'] for d in act),
                  verified=len(yes),wrong=sum(not d['valid'] for d in yes),
                  pending=len(act)-len(feedback),withheld=sum(not d['yes'] for d in act),
                  last_over100=sum(d['last_ms']>100 for d in act),first_over100=sum(d['first_ms']>100 for d in act),
                  **{k:quantiles([d[k] for d in act]) for k in ('compute_ms','last_ms','first_ms')})
    for r in rows:
        if r['status']=='block' and len(r['actions'])==2:
            pairs.append(r['actions']['gru']['yes']==r['actions']['stop']['yes'])
    ret.update(coincident_decisions=len(pairs),coincident_same_approval=sum(pairs))
    return ret

def main():
    import fcntl
    from periphery import SPI
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seconds',type=int,required=True)
    a=p.parse_args()
    if not 20<=a.seconds<=6500:p.error('20 to 6500 seconds')
    a.out.mkdir()
    device='/dev/spidev0.3'
    apps=policies()
    counts=dict(samples=0,missed_ticks=0,blocks=0,resets=0,calibrations=0)
    traces=[]
    rows=[]
    with open(device,'rb') as lock,(a.out/'events.jsonl').open('x',buffering=1) as f:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spi=SPI(device,0,1000000)
        try:
            with Icm20948(spi).aktif() as imu:
                start=time.monotonic()
                cpu=time.process_time()
                next_log=0
                next_trace=0
                for e in events(read(imu,a.seconds,counts),apps):
                    print(json.dumps(e,allow_nan=False,separators=(',',':')),file=f)
                    if e['status']=='block':
                        counts['blocks']+=1
                        if e['actions'] or e['feedback']:rows.append(e)
                    elif e['status']=='reset':counts['resets']+=1
                    elif e['status']=='calibrated':counts['calibrations']+=1
                    elapsed=time.monotonic()-start
                    if elapsed>=next_trace:
                        traces.append(dict(load_snapshot(),s=elapsed,rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
                        next_trace+=10
                    if elapsed>=next_log:
                        print(round(elapsed,1),counts,len(rows),flush=True)
                        next_log+=60
                counts.update(seconds=time.monotonic()-start,requested=a.seconds)
                counts['process_one_core_pct']=100*(time.process_time()-cpu)/counts['seconds']
        finally:
            spi.close()
    traces.append(dict(load_snapshot(),s=counts['seconds'],rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    counts['system_busy_pct']=100*(traces[-1]['busy']-traces[0]['busy'])/(traces[-1]['ticks']-traces[0]['ticks'])
    counts['peak_temperature_C']=max(x for tr in traces for x in tr['temperatures_C'])
    counts['peak_rss_kb']=traces[-1]['rss_kb']
    result=summary(rows,counts)
    for k,obj in [('summary',result),('load',traces)]:
        (a.out/(k+'.json')).write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
    print(json.dumps(result,allow_nan=False),flush=True)
    if not all(result[k]['confirmed'] for k in apps):raise RuntimeError('no verified target')

if __name__=='__main__':main()
