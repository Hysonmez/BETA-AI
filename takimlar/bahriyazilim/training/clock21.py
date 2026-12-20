"""End-to-end CPU replay. Device timestamps drive an accelerated, single-threaded clock.
Carry unfinished work into the next packet. No synthetic sensor or actuator.
"""
import argparse,csv,json,platform,time
from pathlib import Path
import numpy as np
from src.upgrade21 import Delivery
from .continuous110 import continuous
from .import_voyage20 import voyages,segments
from .replay21 import NEW

class Clock:
    def __init__(self):
        self.now=0
        self.started=time.perf_counter_ns()
    def enter(self,stamp):
        self.now=max(self.now,int(stamp))
        self.started=time.perf_counter_ns()
    def __call__(self):
        return self.now+time.perf_counter_ns()-self.started
    def leave(self):self.now=self()

def inputs(dimda):
    for key,ix,ts,x in continuous():
        yield key,set(map(int,ix)),ts,x
    if dimda:
        for key,t,x in voyages(NEW):
            for a,b in segments(t):
                if b-a>=300:
                    yield key+'-'+str(a),set(range(19,(b-a)//10-10,50)),t[a:b]-t[a],x[a:b]

def run(out,repeats=1,dimda=False,cautious=False):
    if not 1<=repeats<=100:raise ValueError('repeats')
    out.mkdir(exist_ok=False,parents=True)
    clk=Clock()
    app=Delivery(clock_ns=clk,cautious=cautious)
    rows=[]
    counters=dict(offers=0,handed=0,aborted=0,bookmarks=0,passive=0,resets=0,
                  selected=0,requests=0,busy=0,settled=0,accepted=0)
    latency=[]
    for rep in range(repeats):
        for key,starts,ts,x in inputs(dimda):
            app.change_vessel()
            clk.now=0
            for j,stamp in enumerate(ts[9::10]):
                want=j in starts
                counters['requests']+=int(want)
                raw=x[j*10:j*10+10]
                clk.enter(stamp)
                row=app.push_imu(j,int(stamp),raw,want)
                offer=row['state']=='selected' and row['decision']=='oner'
                sent=bool(offer and app.take(row))
                end=clk()
                cost=(end-stamp)*1.e-6
                counters['aborted']+=int(row['state']=='aborted')
                counters['offers']+=int(offer)
                counters['handed']+=int(sent)
                counters['bookmarks']+=int('passive_target' in row)
                counters['passive']+=int('passive_reading' in row)
                counters['selected']+=int(row['state']=='selected')
                counters['resets']+=int(row['state']=='reset')
                counters['settled']+=int(row.get('settled',False))
                counters['busy']+=int(row.get('incoming')=='busy')
                counters['accepted']+=int(row.get('incoming')=='accepted')
                if row['state'] in ('selected','aborted'):
                    latency.append(float(cost))
                    rows.append([rep,key,row['request_seq'],j,int(offer),int(sent),row['state'],round(cost,6)])
                clk.leave()
    data=dict(**counters,machine=platform.machine(),engine='CPU',repeats=repeats,
        dimda=dimda,cautious=cautious,mode='accelerated_recording_with_cpu_backlog',
        p95_ms=float(np.percentile(latency,95)) if latency else None,
        max_ms=max(latency,default=None))
    with (out/'events.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('pass key request selected_block offer handed state ms'.split())
        w.writerows(rows)
    (out/'summary.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--dimda',action='store_true')
    p.add_argument('--cautious',action='store_true')
    a=p.parse_args()
    run(a.out,a.repeats,a.dimda,a.cautious)
