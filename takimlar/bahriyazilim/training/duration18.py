"""Accelerated, single-thread O1-14 stationary stream with real CPU and handoff times."""
from collections import Counter
import argparse
import json
from pathlib import Path
import time
import numpy as np
from src.stream18 import Delivery
from .durability17 import rows, SHA


def run(out, paced=False):
    out.mkdir(exist_ok=False,parents=True)
    clock=time.perf_counter_ns
    offset=0
    if paced:
        from src.paced18 import PacedDelivery
        app=PacedDelivery(clock_ns=lambda:clock()+offset)
    else:
        app=Delivery(clock_ns=lambda:clock()+offset)
    waiting=None
    counts=Counter()
    choices=Counter()
    start=clock()
    costs=[]
    events=[]
    for i,stamp,g,rms,missing in rows():
        if i!=counts['blocks']:
            raise ValueError('broken input')
        counts['blocks']+=1
        if missing:
            counts['missed_ticks']+=missing
            counts['lost_target']+=int(waiting is not None)
            app.reset()
            waiting=None
            continue
        want=i%50==19
        counts['requests']+=want
        before=clock()
        offset=stamp-before
        row=app.push(i,stamp,g,rms,want)
        state=row['state']
        take=state=='selected' and app.take(row)
        elapsed=(clock()-before)*1.e-6
        if state=='reset':
            counts['reset']+=1
            waiting=None
            continue
        if waiting is not None and waiting==i:
            if row.get('observed_seq')!=i:
                raise ValueError('unverified delivery')
            counts['verified']+=1
            counts['wrong']+=int(rms>1.5)
            waiting=None
        if want:
            counts[row['incoming']]+=1
        counts['settled']+=int(row.get('settled',False))
        if state in ('wait','selected','shadow','aborted'):
            costs.append(elapsed)
        if state in ('selected','aborted'):
            counts[state]+=1
            choices[row['model']]+=1
            counts['recommended']+=int(row['decision']=='oner')
            if take:
                counts['delivered']+=1
                waiting=i+2
            events.append([i,row['model'],state,row.get('reason'),bool(take),round(elapsed,6)])
    counts['unfinished']=counts['accepted']-counts['selected']-counts['aborted']
    result=dict(schedule='paced' if paced else 'joint',source='O1-14 stationary log, accelerated replay',source_sha=SHA,
                seconds=(clock()-start)*1.e-9,counts=dict(counts),models=dict(choices),
                step_ms=dict(zip(['median','p95','max'],np.percentile(costs,[50,95,100]))))
    if counts['blocks']!=53979 or counts['missed_ticks']!=6:
        raise ValueError('source length')
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (out/'events.json').write_text(json.dumps(events,allow_nan=False)+'\n')
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--paced',action='store_true')
    a=p.parse_args()
    run(a.out,a.paced)
