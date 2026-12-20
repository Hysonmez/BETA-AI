"""Frozen high-frequency precommit replay and optional phase-shift audit."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import platform
import time

import numpy as np
import onnxruntime as ort
from src.hf19 import ROOT, DOC, Predictor, accept
from .confirm17 import DATA, load

DEADLINE=.9000001


def verify():
    lock = DOC/'locked.sha256'
    for s in lock.read_text().splitlines():
        expected,path = s.split('  ',1)
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=expected:
            raise ValueError('changed before replay: '+path)
    return hashlib.sha256(lock.read_bytes()).hexdigest()


def predict(p,x,single):
    out=[]
    elapsed=[]
    for j in range(9):
        block=x[:,10*j:10*j+80,:3]
        if not single:
            d=p.batch(block)
            values=np.stack([d[k] for k in ('mu','upper','prob')],1)
        else:
            rows=[]
            for h in block:
                tic=time.perf_counter_ns()
                d=p.infer(h)
                elapsed.append((time.perf_counter_ns()-tic)*1.e-6)
                rows.append([d[k] for k in ('mu','upper','prob')])
            values=np.array(rows)
        out.append(values)
    return np.stack(out,1),elapsed


def gates(z,cutoff):
    mu,q,prob=z.transpose(2,0,1)
    if cutoff is None:
        raise ValueError('locked calibrated policy expected')
    return {name:accept(mu,q,prob,th) for name,th in
            (('cal',cutoff),('strict',None),('probe',.5))}


def summarize(z,flags,y,dt,lead):
    # Choose the earliest admissible output before inspecting any target.
    ids=np.flatnonzero(flags.any(1))
    slot=flags.argmax(1)[ids]
    values=y[ids,slot]
    late=dt[ids,slot]>DEADLINE
    wrong=values>1.5
    first=lead[ids,slot]
    labels=y[:,:9]
    ok=(y<=1.5)&(dt<=DEADLINE)
    truth=ok[:,:9]
    q=z[:,:,1]
    probability=z[:,:,2]
    return dict(n=len(z),opp=int(ok.any(1).sum()),reachable=int(truth.any(1).sum()),
                yes=len(ids),correct=int((~wrong&~late).sum()),wrong=int(wrong.sum()),
                late=int(late.sum()),both=int((late&wrong).sum()),
                lead_min_ms=float(first.min()) if len(first) else None,
                lead_median_ms=float(np.median(first)) if len(first) else None,
                mae=float(abs(z[:,:,0]-labels).mean()),
                brier=float(((probability-(labels<=1.5))**2).mean()),
                upper_coverage=float((q>=labels).mean()),
                max_p=float(probability.max()),
                max_feasible_p=float(probability[truth].max()) if truth.any() else None)


def write_csv(path,items):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0])
        w.writeheader()
        w.writerows(items)


def evaluate(dest, single=False):
    lock=verify()
    p=Predictor()
    t=[]
    submissions=[]
    group_data={}
    method_trace={}
    for record in json.loads((DATA/'manifest.json').read_text()):
        x,ns,start,y,dt,ix=load(record)
        key,group = record['key'],record['group']
        z,times=predict(p,x,single)
        t.extend(times)
        method_trace[key]=z
        offered=gates(z,p.cutoff)['cal']
        lead=(start[:,:9]-ns[:,79:160:10])*1.e-6
        group_data.setdefault(group,[]).append((z,y,dt,lead))
        for i,j in zip(np.flatnonzero(offered.any(1)),offered.argmax(1)[offered.any(1)]):
            mu,up,prob=z[i,j]
            submissions.append(dict(group=group,key=key,index=int(ix[i]),slot=int(j),target=int(ix[i]+j+2),
                 mu=mu,upper=up,prob=prob,actual=y[i,j],delay_ms=1000*dt[i,j],lead_ms=lead[i,j],
                 wrong=int(y[i,j]>1.5),late=int(dt[i,j]>DEADLINE)))
    metrics={}
    for group,part in group_data.items():
        z,y,dt,lead=[np.concatenate(x) for x in zip(*part)]
        for method,flags in gates(z,p.cutoff).items():
            r=summarize(z,flags,y,dt,lead)
            metrics[group+'.'+method]=r
            print(group,method,r['n'],r['correct'],r['wrong'],r['late'],round(r['max_p'],4))
    cost=dict(zip(('p50','p95','max'),np.percentile(t,[50,95,100]))) if t else None
    meta=dict(lock=lock,columns=['mu','upper','prob'],machine=platform.machine(),numpy=np.__version__,
              ort=ort.__version__,single=single,step_ms=cost,summary=metrics)
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'metrics.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(dest/'trace.npz',**method_trace)
    if submissions:
        write_csv(dest/'calls.csv',submissions)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--batch',action='store_true')
    args=parser.parse_args()
    evaluate(args.destination,single=not args.batch)
