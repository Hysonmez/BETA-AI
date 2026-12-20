"""Live STABIL production advisory. No trigger, simulated values, or external computing."""
from pathlib import Path
import argparse,json,fcntl,time
from .endurance08 import blocks
from .icm import Icm20948
from .live import read
from .final08 import Stable,Production

def decisions(samples,model):
    engine=Production(model)
    for value in blocks(samples):
        if 'fault' in value:
            engine.reset()
            yield dict(value,state='reset')
            continue
        start=time.perf_counter_ns()
        r=engine.push(value['t'],value['g'],value['rms'])
        yield dict(t=value['t'],g=value['g'].tolist(),rms=value['rms'],ms=(time.perf_counter_ns()-start)/1e6,**r)

if __name__=='__main__':
    from periphery import SPI
    parser=argparse.ArgumentParser()
    parser.add_argument('--seconds',type=int,default=90)
    parser.add_argument('--motor',default='cpu',choices=['cpu','tidl8','tidl16'])
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    if not 10<=a.seconds<=3600:parser.error('10–3600 s')
    m=Stable(a.motor)
    path='/dev/spidev0.3'
    a.out.parent.mkdir(exist_ok=True,parents=True)
    selected=0
    with open(path,'rb') as lock,a.out.open('x') as f:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spi=SPI(path,0,1000000)
        try:
            with Icm20948(spi).aktif() as imu:
                for r in decisions(read(imu,a.seconds),m):
                    msg=json.dumps(dict(source='ICM-20948',motor=m.motor,**r),allow_nan=False)
                    print(msg,file=f,flush=True)
                    if r['state'] in ('selected','reset'):print(msg,flush=True)
                    selected+=int(r['state']=='selected')
        finally:spi.close()
    if not selected:raise RuntimeError('No valid task')
