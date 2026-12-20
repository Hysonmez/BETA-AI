"""Exclusive live O1 ICM-20948 test. Never actuates. Joint causal decisions."""
import argparse,fcntl,json,time
from pathlib import Path
from .guarded_live16 import observe,summary
from .live16 import read
from src.icm import Icm20948
from src.stream18 import Delivery

def run(out,seconds,paced=False):
    from periphery import SPI
    if not 15<=seconds<=900:raise ValueError("invalid duration")
    if time.get_clock_info("perf_counter").implementation!=time.get_clock_info("monotonic").implementation:
        raise RuntimeError("incompatible clocks")
    out.mkdir(parents=True,exist_ok=False)
    if paced:
        from src.paced18 import PacedDelivery
        app=PacedDelivery()
    else:
        app=Delivery()
    sensor='/dev/spidev0.3'
    counts=dict(samples=0,missed_ticks=0,requested=seconds)
    records=[]
    with open(sensor,'rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spi=SPI(sensor,0,1000000)
        try:
            with Icm20948(spi).aktif() as imu:
                start=time.monotonic()
                with (out/'events.jsonl').open('x',buffering=1) as f:
                    for e in observe(read(imu,seconds,counts),app):
                        records.append(e)
                        print(json.dumps(e,allow_nan=False,separators=(',',':')),file=f)
                counts['seconds']=time.monotonic()-start
        finally:spi.close()
    info=dict(summary(records),**counts)
    (out/'summary.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(json.dumps(info),flush=True)
    if not info['verified']:raise RuntimeError('no completed target')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seconds',type=int,default=120)
    p.add_argument("--paced",action="store_true")
    args=p.parse_args()
    run(args.out,args.seconds,args.paced)
