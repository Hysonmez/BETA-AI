"""One producer, one clock, two different outputs. No real actuator.

The input cursor advances exactly once. CPU time on one sample can delay the
next one. Do not use future target samples to trigger or retry a decision.
"""
import argparse,csv,json,platform,time
from pathlib import Path
import numpy as np
from src.pipeline110 import Delivery
from src.window110 import RollingSelector,TelemetryFault
from .continuous110 import continuous
from .replay110 import verify

def run(out):
    out.mkdir(exist_ok=False,parents=True)
    lock=verify()
    clock=time.perf_counter_ns
    offset=0
    now=lambda:clock()+offset
    rows=[]
    problems=[]
    costs=[]
    lag=[]
    with Delivery(clock_ns=now) as ai:
        cuts=RollingSelector(clock_ns=now)
        for key,ix,t,x in continuous():
            ai.reset()
            cuts.reset()
            requests={int(i)*10+9:int(i) for i in ix}
            backlog=0
            events={}
            for seq,stamp in enumerate(t):
                start=clock()
                stamp=int(stamp)
                offset=max(stamp,backlog)-start
                lag.append(max(0,backlog-stamp)*1e-6)
                want=seq in requests
                if want:
                    origin=requests[seq]
                    events[origin]=dict(key=key,ix=origin,early=False,recorded=False,selected=False,
                                        trigger_ms=None,recorded_ms=None,slot=None,rms10=None,rms100=None)
                try:
                    w=cuts.push(seq,stamp,x[seq,:3],request=want)
                except TelemetryFault as e:
                    w=None
                    problems.append(dict(key=key,seq=seq,issue=str(e)))
                    if want:raise
                if seq%10==9:
                    e=ai.push_imu(seq//10,stamp,x[seq-9:seq+1],want)
                    if e['state']=='reset':raise RuntimeError('invalid IMU timeline')
                    if want and e['incoming']!='accepted':raise RuntimeError('busy')
                    if e['state'] in ('selected','aborted'):
                        delivered=bool(e['state']=='selected' and e['decision']=='oner' and ai.take(e))
                        r=events[e['request_seq']]
                        r.update(early=delivered,slot=int(e['slot']),selected=True,
                                 trigger_ms=(now()-stamp)*1.e-6,decision=ai.team.event['decision'],
                                 expired=e['state']=='aborted')
                if w is not None:
                    window=cuts.take(w)
                    if window is not None:
                        r=events[w.request_seq//10]
                        r.update(recorded=True,recorded_ms=(now()-w.request_ns)*1.e-6,
                                 rms10=w.rms10,rms100=w.weighted)
                backlog=now()
                costs.append((clock()-start)*1.e-6)
            # Reverse audit starts only after the whole stream ended.
            for r in events.values():
                if not r['selected']:raise RuntimeError('incomplete request')
                first=(r['ix']+2)*10
                start=first+10*r['slot']
                truth=float(np.sqrt(np.square(x[start:start+10,:3].astype('d')).sum()/10))
                wait=(int(t[start+9])-int(t[first+9]))*1e-6
                slack=(int(t[start])-int(t[start-11]))*1e-6-r['trigger_ms']
                r.update(actual=truth,wait_ms=wait,slack_ms=slack)
                rows.append(r)
    def summary(a):return dict(zip(['p50','p95','max'],map(float,np.percentile(a,[50,95,100]))))
    actual=[r for r in rows if r['early']]
    record=[r for r in rows if r['recorded']]
    both=[r for r in actual if r['recorded']]
    report=dict(machine=platform.machine(),lock=lock,n=len(rows),samples=len(costs),
           early=len(actual),recorded=len(record),both=len(both),
           unique=len(actual)+len(record)-len(both),
           early_invalid=sum(r['actual']>1.5 or r['slack_ms']<20 or r['wait_ms']>900.0001 for r in actual),
           closed_invalid=sum(max(r['rms10'],r['rms100'])>1.5 or r['recorded_ms']>900 for r in record),
           expired=sum(r['expired'] for r in rows),issues=problems,cpu_ms=summary(costs),queue_ms=summary(lag))
    with (out/'events.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    run(p.parse_args().out)
