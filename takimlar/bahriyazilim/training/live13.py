"""Time the unmodified live12 monitor on a monotonic clock, from the SPI call.
Store block events only. No sensor conversion, network, display or actuator timing.
"""
from collections import deque
import argparse
import json
from pathlib import Path
import time
import numpy as np
from src.live12 import monitor
from src.predict09 import Candidate

def quantiles(samples):
    if not samples:
        return None
    return dict(zip(('p50','p95','p99','max'),np.percentile(samples,[50,95,99,100]).tolist()))

def timed(imu, seconds, model, clock=time.monotonic_ns, sleep=time.sleep):
    calls=deque(maxlen=10)
    def stream():
        start=clock()
        n=0
        while n<seconds*100:
            sleep(max(0,(start+n*10_000_000-clock())/1e9))
            before=clock()
            value=imu.olcum()
            after=clock()
            calls.append((before,after))
            yield (after-start)/1e9,value
            n=max(n+1,(after-start)//10_000_000)
    for event in monitor(stream(),model):
        ready=clock()
        if 'index' in event:
            begin,end=calls[-1]
            event.update(spi_ms=(end-begin)/1e6,from_last_ms=(ready-begin)/1e6,
                         from_read_end_ms=(ready-end)/1e6,from_first_ms=(ready-calls[0][0])/1e6)
        yield event

def report(events):
    blocks=[r for r in events if 'index' in r]
    primary=[r for r in blocks if 'primary' in r]
    keys=('spi_ms','compute_ms','from_last_ms','from_read_end_ms','from_first_ms')
    def stats(rows):
        return dict(n=len(rows), **{k:quantiles([r[k] for r in rows]) for k in keys},
                    last_over100=sum(r['from_last_ms']>100 for r in rows),
                    first_over100=sum(r['from_first_ms']>100 for r in rows))
    pending=None
    completed=[]
    for row in events:
        if row['status']=='reset':
            pending=None
        if pending is not None and row.get('index')==pending:
            completed.append(row['rms'])
            pending=None
        if 'primary' in row and row['primary']['decision']=='oner':
            pending=row['index']+2
    return dict(blocks=stats(blocks),decisions=stats(primary),resets=sum(e['status']=='reset' for e in events),
                approved=sum(e['primary']['decision']=='oner' for e in primary),
                verified=len(completed),wrong=sum(v>1.5 for v in completed))

def load_snapshot():
    with open('/proc/stat') as stat:
        ticks=list(map(int,stat.readline().split()[1:9]))
    temps=[int(p.read_text())/1000 for p in sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp'))]
    return dict(busy=sum(ticks)-sum(ticks[3:5]),ticks=sum(ticks),temperatures_C=temps)

def main():
    import fcntl
    from periphery import SPI
    from src.icm import Icm20948
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seconds',default=180,type=int)
    a=p.parse_args()
    if not 20<=a.seconds<=3600:
        p.error('20–3600 s')
    a.out.mkdir()
    model=Candidate()
    device='/dev/spidev0.3'
    rows=[]
    traces=[]
    with open(device,'rb') as lock,(a.out/'events.jsonl').open('x') as f:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spi=SPI(device,0,1000000)
        try:
            with Icm20948(spi).aktif() as imu:
                start=time.monotonic()
                cpu=time.process_time()
                traces.append(load_snapshot())
                for e in timed(imu,a.seconds,model):
                    rows.append(e)
                    print(json.dumps(e,allow_nan=False),file=f,flush=True)
                    if time.monotonic()-start>=5*len(traces):
                        traces.append(load_snapshot())
                elapsed=time.monotonic()-start
                used=time.process_time()-cpu
                traces.append(load_snapshot())
        finally:
            spi.close()
    result=report(rows)
    delta=lambda k: traces[-1][k]-traces[0][k]
    result.update(source='ICM-20948 SPI O1',seconds=elapsed,process_pct_one_core=100*used/elapsed,
                  system_busy_pct=100*delta('busy')/delta('ticks'),load=traces)
    (a.out/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='load'})
    if not result['decisions']['n']:
        raise RuntimeError('No decisions')
if __name__=='__main__':
    main()
