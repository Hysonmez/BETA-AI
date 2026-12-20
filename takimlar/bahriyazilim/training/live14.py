"""CPU hybrid in shadow mode. A live measurement never triggers an actuator."""
import argparse,json,time
from collections import deque
from pathlib import Path
import numpy as np
from src.live import Guard,Fusion
from src.model14 import Net
from src.policy14 import Policy
from src.predict09 import Candidate
from .live13 import report,load_snapshot

def monitor(samples,app):
    guard=Guard()
    calibration=[]
    block=[]
    fusion=None
    for t,raw in samples:
        v=np.asarray(raw,dtype=float)
        err='invalid' if v.shape!=(6,) or not np.isfinite(t) else guard.push(t,v)
        if not err and fusion is None:
            calibration.append(v.copy())
            if len(calibration)<200:
                continue
            try:
                fusion=Fusion(calibration,.5)
                yield dict(t=float(t),status='calibrated')
                continue
            except RuntimeError:
                err='calibration'
        if err:
            app.reset()
            guard=Guard()
            calibration.clear()
            block.clear()
            fusion=None
            yield dict(status='reset',reason=err)
            continue
        block.append((v[3:]-fusion.bias)*fusion.rot)
        if len(block)<10:
            continue
        before=time.perf_counter_ns()
        z=np.asarray(block)
        block.clear()
        rms=float(np.sqrt(np.mean(np.sum(z*z,axis=1))))
        i=app.counter
        row=app.push(float(t),z.mean(0),rms)
        event=dict(t=float(t),status=row['state'],rms=rms,index=i)
        if row['state']=='selected':
            event['primary']=row
        if row['state']=='wait':
            event['slot']=row['slot']
        event['compute_ms']=(time.perf_counter_ns()-before)*1e-6
        yield event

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
    model=Policy(Net(),Candidate())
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
    result.update(faults=sum(e.get('primary',{}).get('fallback',False) for e in rows),model='wave14+gru+trend',source='ICM-20948 SPI O1',seconds=elapsed,process_pct_one_core=100*used/elapsed,
                  system_busy_pct=100*delta('busy')/delta('ticks'),load=traces)
    (a.out/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='load'})
    if not result['decisions']['n']:
        raise RuntimeError('No decisions')
if __name__=='__main__':
    main()
