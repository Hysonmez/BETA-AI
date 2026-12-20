"""Play continuous six-axis stream on the device. Retain real processing, skip idle time."""
from collections import Counter
import json,time,argparse,platform
from pathlib import Path
import numpy as np
from .continuous110 import continuous
from .replay110 import verify
from src.dispatch110 import Delivery

def run(out):
    lock=verify()
    clock=time.perf_counter_ns
    offset=0
    offset=[0]
    with Delivery(clock_ns=lambda:clock()+offset[0]) as app:
        return measure(app,out,lock,clock,offset)

def measure(app,out,lock,clock,offset):
    out.mkdir(exist_ok=False,parents=True)
    counts=Counter()
    rows=[]
    ti=clock()
    for key,ix,t,x in continuous():
        app.reset()
        deadlines={}
        requests=set(map(int,ix))
        times=t[9::10]
        pending=None
        for seq,stamp in enumerate(times):
            if pending is not None and pending['target']==seq:
                # All samples of the target have now been acquired.
                y=float(np.sqrt(np.square(x[seq*10:(seq+1)*10,:3].astype('d')).sum()/10))
                dt=(int(stamp)-int(times[pending['ix']+2]))*1.e-6
                valid=(dt<=900.0001 and y<=1.50 and pending['lead_ms']-pending['through_ms']>=20.)
                pending.update(actual=y,delay_ms=dt)
                if pending['delivered']:counts['correct' if valid else 'invalid']+=1
                pending=None
            want=seq in requests
            counts['blocks']+=1
            start=clock()
            offset[0]=int(stamp)-start
            e=app.push_imu(seq,int(stamp),x[10*seq:10*(seq+1)],want)
            status=e['state']
            hand=bool(status=='selected' and e['decision']=='oner' and app.take(e))
            through=(clock()-start)*1.e-6
            if status=='reset':raise RuntimeError((key,seq,e.get('reason')))
            if want:
                counts['requests']+=1
                if e['incoming']!='accepted':raise RuntimeError('request dropped')
            if status in ('selected','aborted'):
                if pending is not None:raise RuntimeError('overlapping request')
                counts[status]+=1
                counts['delivered']+=int(hand)
                counts['positive']+=int(app.team.event['decision']=='oner')
                counts['through_over_20ms']+=int(through>20)
                target=seq+2
                # Future time is inspected only for the audit, after take().
                pending=dict(key=key,ix=int(e['request_seq']),slot=int(e['slot']),target=target,
                    reason=app.team.event['reason'],decision=app.team.event['decision'],state=status,delivered=hand,
                    through_ms=through,lead_ms=(int(t[target*10])-int(stamp))*1.e-6)
                rows.append(pending)
        if pending is not None:raise RuntimeError('missing target')
        print('closed',key,len(rows),flush=True)
    times=np.array([r['through_ms'] for r in rows])
    if len(rows)!=173 or counts['requests']!=173 or counts['blocks']!=8550:raise ValueError('scope')
    report=dict(lock=lock,machine=platform.machine(),elapsed_s=(clock()-ti)*1.e-9,
        type='uninterrupted recorded IMU, idle removed, real CPU timings',
        mode='overlap',counts=dict(counts),invalid=counts['invalid'],timing_ms=dict(zip(['p50','p95','max'],map(float,np.percentile(times,[50,95,100])))),
        offers=[r for r in rows if r['decision']=='oner'])
    (out/'events.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    run(p.parse_args().out)
