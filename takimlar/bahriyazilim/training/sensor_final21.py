"""One approved O1 session. Physical ICM-20948 only. No playback or actuation."""
import argparse
import fcntl
import json
from pathlib import Path
import signal
import sys
import time
from .live16 import read
from .observe_final21 import observe,summary
from .soak_final21 import heat,memory,percent,system_cpu
from src.upgrade21 import Delivery
from src.icm import Icm20948


def stop(signum,frame):
    raise InterruptedError("physical acquisition stopped")


def main(out,seconds):
    from periphery import SPI
    if not 15<=seconds<=900:raise ValueError("duration")
    if time.get_clock_info("perf_counter").implementation!=time.get_clock_info("monotonic").implementation:
        raise RuntimeError("incompatible clocks")
    app=Delivery(cautious=True)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGHUP,stop)
    out.mkdir(parents=True,exist_ok=False)
    src='/dev/spidev0.3'
    counts=dict(samples=0,missed_ticks=0,requested=seconds)
    items=[]
    with open(src,'rb') as lock, (out/'events.jsonl').open('x',buffering=1) as journal:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spi=SPI(src,0,1000000)
        try:
            with Icm20948(spi).aktif() as imu:
                started=time.monotonic()
                last=0.
                old=system_cpu()
                for info in observe(read(imu,seconds,counts),app):
                    items.append(info)
                    t=time.monotonic()-started
                    mild,rough=app.team.memory.history
                    item=dict(info,timestamp=t,mild=len(mild),rough=len(rough))
                    line=json.dumps(item,allow_nan=False)
                    print(line,file=journal)
                    print(line,flush=True)
                    if t-last>=1.:
                        cpu=system_cpu()
                        metric=dict(source="O1-21",t=t,cpu=percent(old,cpu),rss=memory(),temp=heat())
                        line=json.dumps(metric,allow_nan=False)
                        print(line,file=journal)
                        print(line,flush=True)
                        old=cpu
                        last=t
                counts['seconds']=time.monotonic()-started
        finally:spi.close()
    status=dict(summary(items),**counts)
    (out/'summary.json').write_text(json.dumps(status,indent=2,allow_nan=False)+'\n')
    print(json.dumps(status),file=sys.stderr)
    if not status['settled']:raise RuntimeError('no completed live request')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seconds',type=int,default=120)
    a=p.parse_args()
    main(a.out,a.seconds)
