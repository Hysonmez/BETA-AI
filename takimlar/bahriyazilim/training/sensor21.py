"""Optional, explicit O1 IMU acquisition. Only run on allocated hardware."""
import argparse,time
from pathlib import Path
from src.upgrade21 import Delivery
from .sensor110 import sample

def run(out,seconds):
    if not 15<=seconds<=900:raise ValueError('duration')
    if time.get_clock_info('perf_counter').implementation!=time.get_clock_info('monotonic').implementation:
        raise RuntimeError('incompatible clocks')
    from periphery import SPI
    out.mkdir(parents=True,exist_ok=False)
    sample(out,seconds,Delivery(cautious=True),SPI)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--seconds',type=int,default=120)
    a=p.parse_args()
    run(a.out,a.seconds)
