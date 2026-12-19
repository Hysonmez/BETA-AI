"""Monitor a configurable measurement task using the unchanged production planner."""
import argparse,json,fcntl
from pathlib import Path
import numpy as np
from .predict09 import Candidate
from .mission10 import PROFILES,Planner
from .budget09 import classify,rate_limit
from .live10 import blocks,read,Icm20948

def monitor(stream,model,profile='standard',angle=None):
    app=Planner(model,profile)
    p=app.profile
    cap=p.budget if angle is None else rate_limit(angle,p.blocks)
    pending=None
    for i,v in enumerate(stream):
        if 'fault' in v:
            pending=None
            app.reset()
            yield dict(state='reset',reason=v['fault'],t=v['t'])
            continue
        r=app.push(v['t'],v['g'],v['rms'])
        if r['state']=='reset':
            pending=None
        if pending is not None and i>=pending[0]:
            start,values,decision=pending
            values.append(v['rms'])
            if len(values)==p.blocks:
                measured=float(np.sqrt(np.mean(np.square(values))))
                yield dict(t=v['t'],state='outcome',actual=measured,limit=cap,
                           above=bool(measured>cap),advice=decision)
                pending=None
        if r['state']=='selected':
            advice=('within' if r['decision']=='oner' else 'withhold') if angle is None else classify(r,angle,p.blocks)
            r.update(limit=cap,advice=advice)
            pending=(i+2,[],advice)
        if r['state']!='idle':yield dict(t=v['t'],**r)

if __name__=='__main__':
    from periphery import SPI
    parser=argparse.ArgumentParser()
    parser.add_argument('--profile',choices=tuple(PROFILES),default='standard')
    parser.add_argument('--angle',type=float,help='nominal angular tolerance in degrees')
    parser.add_argument('--seconds',type=int,default=90)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    if not 10<=a.seconds<=3600:parser.error('10–3600 s')
    if a.angle is not None:rate_limit(a.angle,PROFILES[a.profile].blocks)
    model=Candidate()
    path='/dev/spidev0.3'
    with open(path,'rb') as lock,a.out.open('x') as out:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spi=SPI(path,0,1000000)
        try:
            with Icm20948(spi).aktif() as imu:
                for r in monitor(blocks(read(imu,a.seconds)),model,a.profile,a.angle):
                    print(json.dumps(r,allow_nan=False),file=out,flush=True)
        finally:spi.close()
