"""Tee only newly generated 10 Hz O1 live16 events; play a separate CANOE track on the O1."""
import argparse
import datetime
import json
import math
import os
import platform
import re
import socket
import time
from pathlib import Path
from .evaluate10 import UNSEEN, ROOT, segment, Planner, Candidate
from .stop16 import Planner as New

TASKS=15
FRAMES=50*TASKS

def follow(path, timeout=1.4):
    """Never rewind. No access to the SPI device, owned exclusively by training.live16."""
    with path.open('rb') as f:
        f.seek(0,os.SEEK_END)
        deadline=time.monotonic()+timeout
        while True:
            pos=f.tell()
            line=f.readline()
            if not line.endswith(b'\n'):
                if line:f.seek(pos)
                if time.monotonic()>deadline:raise RuntimeError('live feed stalled')
                time.sleep(.006)
                continue
            deadline=time.monotonic()+timeout
            if abs(time.time()-os.fstat(f.fileno()).st_mtime)>timeout:raise RuntimeError('stale feed')
            yield json.loads(line)

class Recorded:
    """A fixed, consecutive prefix. Only read a target after simulated completion."""
    def __init__(self,pair):
        self.key=UNSEEN[0]
        self.ix,self.t,self.g,self.y=segment(ROOT/'test-seti',self.key)[:4]
        if any(b-a!=50 for a,b in zip(self.ix[:TASKS-1],self.ix[1:TASKS])):raise RuntimeError('gap')
        self.apps={'gru':Planner(Candidate())}
        if pair:self.apps['stop']=New()
        self.pending={}
        self.seq=0

    def step(self,seq):
        if self.seq!=seq or seq>=FRAMES:raise ValueError('out of order')
        self.seq+=1
        n,k=divmod(seq,50)
        if k==0:self.pending.clear()
        row=dict(id=n+1,k=k,source=self.key,request=int(self.ix[n]),actions={},feedback={})
        j=k-19
        for key,app in self.apps.items():
            if key not in self.pending and 0<=j<=app.profile.cap:
                start=time.perf_counter_ns()
                r=app.evaluate(self.g[n,j:j+20],j)
                if r['fallback']:raise RuntimeError('fault')
                if r['state']=='selected':
                    rec=dict(slot=j,mu=r['estimate'],upper=r['upper'],yes=r['decision']=='oner',
                             wait=1000*float(self.t[n,19+j]-self.t[n,19]),
                             cpu_ms=(time.perf_counter_ns()-start)*1e-6)
                    self.pending[key]=rec
                    row['actions'][key]=rec.copy()
            if key in self.pending and k==21+self.pending[key]['slot']:
                s=self.pending[key]
                actual=float(self.y[n,s['slot']])
                app.cal.observe(s['mu'],actual)
                row['feedback'][key]=dict(s,actual=actual,valid=actual<=1.5,first=float(self.y[n,0]))
        if 21<=k<31:row['rms']=float(self.y[n,k-21])
        if k==30 and len(self.pending)!=len(self.apps):raise RuntimeError('unresolved')
        return row

def frames(events,pair,live):
    host=socket.gethostname().upper()
    device=host if live and re.fullmatch(r"O1-[0-9]{2}",host) else "O1"
    rec=Recorded(pair)
    index=None
    prev=None
    seq=0
    # Start on a natural task boundary, irrespective of its result.
    for event in events:
        if event['status']!='block':raise RuntimeError('live sensor reset')
        idx=event['index']
        if index is None:
            if idx%50:continue
            index=idx
        t=event['t']
        if idx!=index+seq or not math.isfinite(t) or (prev is not None and not .04<=t-prev<=.16):
            raise RuntimeError('noncontiguous stream')
        prev=t
        sensors={k:event[k] for k in ('t','index','gyro','rms','spi_ms','skipped','total_ms')}
        for k in ('actions','feedback'):sensors[k]={a:b for a,b in event[k].items() if a in rec.apps}
        yield dict(seq=seq,device=device,live=live,pair=pair,imu=sensors,boat=rec.step(seq),arch=platform.machine(),
                   utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='milliseconds'))
        seq+=1
        if seq==FRAMES:return
    raise RuntimeError('incomplete feed')

def main():
    p=argparse.ArgumentParser()
    how=p.add_mutually_exclusive_group(required=True)
    how.add_argument('--follow',type=Path)
    how.add_argument('--replay',type=Path)
    p.add_argument('--pair',action='store_true')
    a=p.parse_args()
    if a.follow:
        if platform.machine() not in ('aarch64','arm64') or not Path('/dev/spidev0.3').exists():
            p.error('O1 sensor required')
        feed=follow(a.follow)
    else:
        def offline():
            with a.replay.open() as f:
                for line in f:
                    v=json.loads(line)
                    if v['status']=='block' or v['status']=='reset':yield v
        feed=offline()
    for e in frames(feed,a.pair,a.follow is not None):
        print(json.dumps(e,allow_nan=False,separators=(',',':')),flush=True)

if __name__=='__main__':main()
