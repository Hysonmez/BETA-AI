"""Optional O1 CPU monitor for the two-stage policy. Never operates a payload."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .adapt12 import Adaptive, LIMIT, summarize
from .predict09 import Candidate
from .live import Guard, Fusion


def monitor(samples, model):
    app=Adaptive(model)
    guard=Guard()
    calibration=[]
    block=[]
    fusion=None
    pending=None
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
            pending=fusion=None
            yield dict(status='reset',reason=err)
            continue
        block.append((v[3:]-fusion.bias)*fusion.rot)
        if len(block)<10:
            continue
        before=time.perf_counter_ns()
        h=summarize(block)
        block.clear()
        event=app.push(float(t),h)
        event.update(t=float(t),compute_ms=(time.perf_counter_ns()-before)*1e-6)
        if event['status']=='reset':
            pending=None
        if pending is not None and event['index']==pending:
            event['outcome']=dict(target=pending,measured=event['rms'],within=event['rms']<=LIMIT)
            pending=None
        if event['status']=='confirmed':
            pending=event['target']
        event['warm_blocks']=len(app.fit.speeds)
        yield event
    if pending is not None or app.pending is not None:
        yield dict(status='incomplete')


def main():
    import fcntl
    from periphery import SPI
    from .icm import Icm20948
    from .live import read
    p=argparse.ArgumentParser()
    p.add_argument('--seconds',type=int,default=180)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if not 20<=args.seconds<=3600:
        p.error('20–3600 saniye')
    model=Candidate()
    device='/dev/spidev0.3'
    total=confirmed=resets=0
    durations=[]
    with open(device,'rb') as lock,args.out.open('x') as out:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spi=SPI(device,0,1000000)
        try:
            with Icm20948(spi).aktif() as imu:
                for event in monitor(read(imu,args.seconds),model):
                    total+=int('primary' in event)
                    confirmed+=int(event['status']=='confirmed')
                    resets+=int(event['status']=='reset')
                    if 'compute_ms' in event:
                        durations.append(event['compute_ms'])
                    text=json.dumps(dict(source='ICM-20948',**event),allow_nan=False)
                    print(text,file=out,flush=True)
                    if event['status']!='tracking' or 'primary' in event or 'outcome' in event:
                        print(text,flush=True)
        finally:
            spi.close()
    if not total:
        raise RuntimeError('Hiçbir tam karar alınamadı')
    print('Ana karar',total,'Ek öneri',confirmed,'Sıfırlama',resets,'Blok p95 ms',np.percentile(durations,95))


if __name__=='__main__':
    main()
