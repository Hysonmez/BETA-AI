"""Real-rate, single-threaded O1 replay of simultaneous recorded CANOE streams."""
from datetime import datetime, timezone
from pathlib import Path
import time
import json
import heapq
import hashlib
import argparse
import numpy as np
from src.task import ROOT
from src.guard16 import GuardedPlanner
from .live13 import quantiles

DOC=ROOT/'docs/v16/pace'
KEYS=sorted(x['key'] for x in json.loads((DOC.parent/'cuts.json').read_text()))
def prepare(path):
    for item in json.loads((DOC.parent/'cuts.json').read_text()):
        key=item['key']
        blob=(path/(key+'.raw')).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==item['sha256']
        a=np.loadtxt(blob.splitlines()[1:-1],delimiter=',',usecols=(0,1,2,3))
        length=50*(item['n']-1)+31
        v=np.rad2deg(a[:10*length,1:4]).reshape(length,10,3)
        end=np.rint(a[9:10*length:10,0]-a[9,0]).astype('int64')*1000
        if np.any(np.diff(a[:length*10,0])<=0) or np.any(abs(np.diff(end)-100000000)>60000000):
            raise ValueError(key+' timing')
        np.savez_compressed(DOC/(key+'.npz'),end=end,gyro=v.mean(1).astype('f'),
                  rms=np.sqrt((v*v).sum(2).mean(1)).astype('f'))
    inputs()

def inputs():
    d={}
    for k in KEYS:
        with np.load(DOC/(k+'.npz'),allow_pickle=False) as p,np.load(ROOT/'data/fresh16'/(k+'.npz'),allow_pickle=False) as z:
            end,g,rms=p['end'],p['gyro'],p['rms']
            assert g.shape==(len(end),3) and rms.shape==end.shape
            assert end[0]==0 and np.all((np.diff(end)>=40000000)&(np.diff(end)<=160000000))
            assert np.isfinite(g).all() and np.isfinite(rms).all()
            ids=z['ix']
            np.testing.assert_array_equal(ids,19+np.arange(len(ids))*50)
            h=ids[:,None]-19+np.arange(31)
            np.testing.assert_array_equal(z['y'],rms[h])
            np.testing.assert_array_equal(z['g'],g[h[:,:29]])
            np.testing.assert_allclose(z['t']-z['t'][:,0:1],(end[h]-end[h[:,0:1]])/1.e9,atol=1.e-7)
            d[k]=(end,g,rms)
    return d

class Clock:
    def __init__(self,realtime):
        self.real=realtime
        self.now=0
    def sample(self):
        return time.monotonic_ns() if self.real else self.now
    def wait(self,when):
        self.now=when
        if self.real:
            while True:
                dt=(when-time.monotonic_ns())/1.e9
                if dt<=0:break
                time.sleep(dt)

def evaluate(live,output):
    data=inputs()
    clock=Clock(live)
    apps={k:GuardedPlanner(clock_ns=clock.sample) for k in KEYS}
    start=clock.sample()+200000000
    offsets={k:start+j*25000000 for j,k in enumerate(KEYS)}
    todo=[(offsets[k],k,0) for k in KEYS]
    heapq.heapify(todo)
    scheduled={}
    timing=[]
    begin=datetime.now(timezone.utc).isoformat()
    with output.open('x',buffering=1) as f:
        while todo:
            stamp,k,i=heapq.heappop(todo)
            end,g,rms=data[k]
            p=apps[k]
            clock.wait(stamp)
            wake=clock.sample()
            r=p.push(i,stamp,g[i],float(rms[i]))
            selected=r['state']=='selected'
            okay=selected and r['decision']=='oner'
            used=okay and p.take(r)
            checked=clock.sample()
            if r['state']=='reset':raise RuntimeError(('unexpected reset',k,i,r))
            timing.append((wake-stamp)*1e-6)
            if 'observed_seq' in r:
                event=scheduled.pop(k)
                assert event['request']+event['slot']+2==i
                event.update(observed=float(rms[i]),wait_ms=(int(end[i])-int(end[event['request']+2]))/1.e6)
                print(json.dumps(event,allow_nan=False),file=f)
            if selected or r['state']=='aborted':
                entry=dict(key=k,request=r['request_seq'],slot=r['slot'],approved=bool(used),
                     queue_ms=(wake-stamp)/1.e6,delivery_ms=(checked-stamp)/1.e6,
                     elapsed_ms=(checked-r['request_end_ns'])/1.e6,call_ms=(checked-wake)/1.e6)
                if not selected or (okay and not used):
                    entry['aborted']='handoff' if selected else r['reason']
                    print(json.dumps(entry,allow_nan=False),file=f)
                else:
                    if k in scheduled:raise RuntimeError('unresolved previous request')
                    scheduled[k]=entry
            if i+1<len(end):heapq.heappush(todo,(offsets[k]+int(end[i+1]),k,i+1))
            if i%3000==2999 and live:print(k,i+1,flush=True)
    assert not scheduled
    return dict(paced=live,begin=begin,end=datetime.now(timezone.utc).isoformat(),
            elapsed_s=(clock.sample()-start)/1.e9,blocks=len(timing),queue_ms=quantiles(timing))

def score(log):
    data=inputs()
    ref={}
    with np.load(DOC.parent/'choices.npz',allow_pickle=False) as d:
        for k in KEYS:
            for i,j,yes in d['stop.holdout.'+k]:ref[k,int(i)]=(int(j),bool(yes))
    rows=list(map(json.loads,log.read_text().splitlines()))
    assert len(rows)==len(ref)==1032
    assert {(v['key'],v['request']) for v in rows}==set(ref)
    for r in rows:
        i,k=r['request'],r['key']
        if 'aborted' in r:continue
        times,g,rms=data[k]
        j=i+r['slot']+2
        assert r['observed']==rms[j] and abs(r['wait_ms']-(times[j]-times[i+2])/1.e6)<1.e-5
        assert 0<=r['slot']<=8
    def summary(group):
        chosen=[r for r in group if 'aborted' not in r]
        accepted=[r for r in chosen if r['approved']]
        return dict(requests=len(group),finished=len(chosen),aborted=len(group)-len(chosen),
                 same=sum((r['slot'],r['approved'])==ref[r['key'],r['request']] for r in chosen),
                 yes=len(accepted),wrong=sum(r['observed']>1.50 for r in accepted),
                 late=sum(r['wait_ms']>900.0001 for r in accepted),
                 right=sum(r['observed']<=1.50 and r['wait_ms']<=900.0001 for r in accepted),
                 delivery=quantiles([r['delivery_ms'] for r in chosen]),
                 queue=quantiles([r['queue_ms'] for r in group]),
                 elapsed=quantiles([r['elapsed_ms'] for r in chosen]))
    return {key:summary([r for r in rows if key=='all' or r['key']==key]) for key in KEYS+['all']}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',type=Path)
    p.add_argument('--paced',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.prepare:prepare(args.prepare)
    args.out.mkdir(exist_ok=False)
    log=args.out/'trace.jsonl'
    meta=evaluate(args.paced,log)
    report=score(log)
    (args.out/'report.json').write_text(json.dumps(dict(meta=meta,results=report),indent=2,allow_nan=False)+'\n')
    print(report['all'])
