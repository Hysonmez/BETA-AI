"""Handoff measurements, keeping the same signal and deadline as serial."""
from pathlib import Path
import argparse,time
from src.pipeline110 import Delivery
from .realtime110 import measure
from .replay110 import verify

def run(out):
    offset=[0]
    clock=time.perf_counter_ns
    lock=verify()
    with Delivery(clock_ns=lambda:clock()+offset[0]) as app:
        measure(app,out,lock,clock,offset,mode='joined')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    run(p.parse_args().out)
