"""Replay a real 90 min O1-14 log on any CPU, fast-forwarding idle time only."""
from pathlib import Path
import argparse,hashlib,gzip,json,time
from collections import Counter
import numpy as np
from src.task import ROOT
from src.service17 import Delivery

LOG=ROOT/'docs/v16/health/long16/events.jsonl.gz'
SHA='b0af6702725b6eb8eea88e54ea109bf63e1fd36d11217bcffc72df8066a89f91'

def origin():
    b=gzip.decompress(LOG.read_bytes())
    if hashlib.sha256(b).hexdigest()!=SHA:raise ValueError('sensor trace changed')
    for line in b.splitlines():
        r=json.loads(line)
        if r['status']!='block':continue
        yield r['index'],round(r['t']*1e9),r['gyro'],r['rms'],r['skipped']

def subset(destination):
    a=np.asarray([[i,t,*g,r,lost] for i,t,g,r,lost in origin()],dtype='<f8')
    np.savez_compressed(destination,imu=a)
    return hashlib.sha256(a.tobytes()).hexdigest()

def rows():
    path=ROOT/'data/replay17.npz'
    if not path.is_file():
        yield from origin()
        return
    with np.load(path,allow_pickle=False) as f:a=f['imu']
    if hashlib.sha256(a.tobytes()).hexdigest()!='b0ffb2cb60d4da8c66ee399cbaadb2b079c812d39a18e4814833d532aafd0af8':raise ValueError('input')
    for i,t,x,y,z,r,lost in a:yield int(i),int(t),[x,y,z],r,int(lost)

def run(out):
    out.mkdir(exist_ok=False,parents=True)
    # A monotonic clock based on logged times. The work inside a block is
    # charged at its actual speed on this processor, not at a simulated speed.
    clock=time.perf_counter_ns
    offset=0
    device=Delivery(clock_ns=lambda:clock()+offset)
    waiting=None
    counts=Counter()
    events=[]
    durations=[]
    start=clock()
    for i,stamp,g,rms,lost in rows():
        if i!=counts['blocks']:raise ValueError('order')
        counts['blocks']+=1
        if lost:
            counts['missed_ticks']+=lost
            counts['dropped_blocks']+=1
            counts['interrupted']+=int(waiting is not None)
            device.reset()
            waiting=None
            continue
        want=i%50==19
        counts['requests']+=want
        before=clock()
        offset=stamp-before
        row=device.push(i,stamp,g,rms,want)
        take=row['state']=='selected' and device.take(row)
        ms=(clock()-before)*1.e-6
        if row['state']=='reset':
            counts['timing_reset']+=1
            waiting=None
            continue
        if waiting is not None and i==waiting:
            if row.get('observed_seq')!=i:raise RuntimeError('no feedback')
            counts['checked']+=1
            counts['wrong']+=int(rms>1.5)
            waiting=None
        if want:counts[row['incoming']]+=1
        if row['state'] in ('aborted','selected','wait'):durations.append(ms)
        if row['state'] in ('aborted','selected'):
            counts[row['state']]+=1
            counts['yes']+=int(row['decision']=='oner')
            if take:
                counts['delivered']+=1
                waiting=i+2
            events.append([i,row['state'],row['decision'],bool(take),row.get('reason'),round(ms,6)])
    counts['unfinished']=counts['accepted']-counts['selected']-counts['aborted']
    result=dict(source='O1-14 stationary log, accelerated replay',source_sha=SHA,seconds=(clock()-start)*1e-9,
                counts=dict(counts),step_ms=dict(zip(['median','p95','max'],np.percentile(durations,[50,95,100]))))
    if counts['blocks']!=53979 or counts['missed_ticks']!=6:raise ValueError('incomplete stream')
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (out/'events.json').write_text(json.dumps(events,allow_nan=False)+'\n')
    print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    run(p.parse_args().out)
