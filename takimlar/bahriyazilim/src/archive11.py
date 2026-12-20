"""Continuous sensors only. Keep GRU forecasts distinct from completed sample checks."""
from .quality11 import DEADLINE, LIMIT, verified
from .mission10 import Planner
import numpy as np

class Archive:
    """Open at the first eligible *completed* block. Keep only an eligible record.
    A gap never extends the deadline. No event from this class triggers hardware.
    """
    def __init__(self):
        self.first = self.prev = None
        self.closed = False
        self.index = 0

    def add(self, t, rms, available=True):
        if self.closed:
            raise RuntimeError('window closed')
        if (not np.isfinite(t) or not np.isfinite(rms) or rms<0 or
                self.prev is not None and not .04<=t-self.prev<=.16):
            self.closed = True
            return dict(state='invalid')
        if self.first is None:
            self.first=t
        elapsed=t-self.first
        self.prev=t
        if elapsed>DEADLINE+1.e-8:
            self.closed=True
            return dict(state='withheld')
        choice=verified([elapsed],[rms],available=[available])
        j=self.index
        self.index+=1
        if choice is not None:
            self.closed=True
            return dict(state='retained',index=j,elapsed=float(elapsed),
                        measured=float(rms),time=float(t),reason=choice.reason)
        if self.index==10 or elapsed>=DEADLINE:
            self.closed=True
            return dict(state='withheld')
        return dict(state='collecting')


def monitor(stream, model):
    """Same 5 s requests as V1.0. Report forecasts and recorded results separately."""
    app=Planner(model)
    buf=None
    for block in stream:
        t=block['t']
        if 'fault' in block:
            app.reset()
            buf=None
            yield dict(t=t,state='reset',reason=block['fault'])
            continue
        i=app.counter
        event=app.push(t,block['g'],block['rms'])
        if event['state']=='reset':
            buf=None
            yield dict(t=t,**event)
            continue
        if i%50==19:
            buf=Archive()
        if event['state']=='selected':
            yield dict(t=t,state='forecast',slot=event['slot'],advice=event['decision'],
                       bound=event['upper'],reason=event['cause'])
        if buf is not None and i%50>=21:
            outcome=buf.add(t,block['rms'],block.get('available',True))
            if buf.closed:
                buf=None
                yield dict(t=t,**outcome)
    if buf is not None:
        yield dict(state='incomplete')


def main():
    from periphery import SPI
    import argparse,json,fcntl
    from pathlib import Path
    from .predict09 import Candidate
    from .live10 import Icm20948,read,blocks
    p=argparse.ArgumentParser()
    p.add_argument('--seconds',type=int,default=300)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if not 10<=args.seconds<=3600:
        p.error('10–3600 seconds')
    model=Candidate()
    with open('/dev/spidev0.3','rb') as lock,args.out.open('x') as f:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spi=SPI('/dev/spidev0.3',0,1000000)
        try:
            with Icm20948(spi).aktif() as imu:
                for event in monitor(blocks(read(imu,args.seconds)),model):
                    print(json.dumps(event,allow_nan=False),file=f,flush=True)
        finally:
            spi.close()

if __name__=='__main__':
    main()
