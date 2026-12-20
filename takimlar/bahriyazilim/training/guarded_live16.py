"""Process an exclusive, physical ICM-20948 input. Demonstration only. No actuator."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from src.guard16 import GuardedPlanner
from src.observed16 import Recorder
from src.icm import Icm20948
from src.live import Guard,Fusion
from .live16 import read
from .live13 import quantiles

def observe(stream,app):
    guard=Guard()
    epoch=0
    bias=[]
    fusion=None
    block=[]
    ends={}
    pending=None
    recorder=Recorder()
    index=0
    app.reset()
    for t,x,spi,start,skipped in stream:
        v=np.asarray(x,dtype=float)
        invalid='invalid' if v.shape!=(6,) else guard.push(t,v)
        if not invalid and not skipped and fusion is None:
            bias.append(v.copy())
            if len(bias)<200:continue
            try:
                fusion=Fusion(bias,.5)
                yield dict(event='calibration',t=t,epoch=epoch)
                continue
            except RuntimeError:invalid='calibration'
        if invalid or skipped:
            # A lost hardware tick after calibration interrupts a whole 10-sample block.
            # Do not treat samples on either side as if they were contiguous.
            yield dict(event='reset',t=t,reason=invalid or 'skipped_tick',interrupted=pending is not None)
            epoch+=1
            index=0
            block.clear()
            bias.clear()
            ends.clear()
            pending=None
            app.reset()
            recorder=Recorder()
            guard=Guard()
            fusion=None
            continue
        block.append((v[3:]-fusion.bias)*fusion.rot)
        if len(block)<10:continue
        a=np.array(block)
        block.clear()
        rms=float(np.sqrt((a*a).sum(1).mean()))
        # Both fields come from the same perf_counter_ns interval on Linux.
        end=int(start+round(spi*1.e6))
        ends[index]=end
        ends.pop(index-14,None)
        r=app.push(index,end,a.mean(0),rms)
        selected=r['state']=='selected'
        yes=selected and r['decision']=='oner'
        accepted=bool(yes and app.take(r))
        now=time.monotonic_ns()
        item=dict(event='block',epoch=epoch,i=index,t=t,rms=rms,status=r['state'],queue=r.get('incoming'))
        if r['state']=='reset':raise RuntimeError('invalid block timing')
        if pending is not None and pending['target']==index:
            if r.get('observed_seq')!=index:raise RuntimeError('feedback mismatch')
            elapsed=(end-ends[pending['request']+2])/1.e9
            status=recorder.close(index,rms,elapsed)
            item['evidence']=dict(request=pending['request'],passed=status.recorded,
                  approved=status.lead_approval,why=status.reason,observed=rms,
                  target_delay_ms=elapsed*1000)
            pending=None
        if selected:
            item.update(slot=r['slot'],approved=yes,delivered=accepted,mu=r['estimate'],upper=r['upper'],
                   total_ms=(now-r['request_end_ns'])*1.e-6,last_sample_ms=(now-start)*1.e-6)
            if not yes or accepted:
                pending=dict(request=r['request_seq'],target=r['target_seq'])
                recorder.commit(pending['request'],r['slot'],accepted)
        elif r['state']=='aborted':
            item['reason']=r.get('reason')
        yield item
        index+=1

def summary(events):
    attempts=[e for e in events if e.get('status')=='selected']
    checks=[e['evidence'] for e in events if 'evidence' in e]
    return dict(events=dict(Counter(e['event'] for e in events)),
             states=dict(Counter(e.get('status') for e in events if e['event']=='block')),
             accepted_requests=sum(e.get('queue')=='accepted' for e in events),
             selected=len(attempts),approved=sum(e['approved'] for e in attempts),
             delivered=sum(e['delivered'] for e in attempts),verified=len(checks),
             observed_within=sum(e['passed'] for e in checks),
             invalid_delivered=sum(e['approved'] and not e['passed'] for e in checks),
             observation_only=sum(not e['approved'] and e['passed'] for e in checks),
             total_ms=quantiles([e['total_ms'] for e in attempts]),
             last_sample_ms=quantiles([e['last_sample_ms'] for e in attempts]))

def main():
    import fcntl
    from periphery import SPI
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seconds',type=int,default=120)
    a=p.parse_args()
    if not 15<=a.seconds<=600:p.error('15 to 600 s')
    if time.get_clock_info('perf_counter').implementation!=time.get_clock_info('monotonic').implementation:
        raise RuntimeError('same monotonic clock required')
    device='/dev/spidev0.3'
    app=GuardedPlanner()
    counts=dict(samples=0,missed_ticks=0,requested=a.seconds)
    a.out.mkdir()
    with open(device,'rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spi=SPI(device,0,1000000)
        try:
            with Icm20948(spi).aktif() as imu:
                started=time.monotonic()
                with (a.out/'events.jsonl').open('x',buffering=1) as out:
                    records=[]
                    for e in observe(read(imu,a.seconds,counts),app):
                        print(json.dumps(e,allow_nan=False,separators=(',',':')),file=out)
                        records.append(e)
                counts['seconds']=time.monotonic()-started
        finally:spi.close()
    ans=dict(summary(records),**counts)
    (a.out/'summary.json').write_text(json.dumps(ans,indent=2,allow_nan=False)+'\n')
    print(json.dumps(ans,allow_nan=False))
    if not ans['verified']:raise RuntimeError('no observations')

if __name__=='__main__':main()
