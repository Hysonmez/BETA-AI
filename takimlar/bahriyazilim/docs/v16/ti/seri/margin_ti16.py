"""Evaluate immutable V1.4 adaptive-CNN replay, using TI-only evidence before optional CPU calls."""
import os
from pathlib import Path
import argparse
import hashlib
import json
import math
import time
import sys

import numpy as np

from archive_ti16 import open_net, digest
from src.model14 import single, decode
from src.policy14 import Policy
from src.final08 import POHANG
from training.eval14 import datasets, check
from training.extra16 import datasets as external
from training.cuts16 import datasets as holdout

# Fixed before the guard experiment. "edge" and "possible" are diagnostic comparisons.
MODES=('cpu','tidl','edge','possible','commit')
GROUPS={'legacy':3286,'prior':173,'holdout':1032,'external':1910}
DEV_MOTION=.0032
NEAR=2*DEV_MOTION
LOGIT=math.log(3.)-.0092
FLOOR=4.*math.log1p(.5*math.expm1(.27))+DEV_MOTION
SAT=32.
COLS=('slot','approved','first','selected','delay','estimate','upper','probability')
TRACE=('elapsed_ns','cpu_ns','ti_ns','guard_ns','cpu_used','trigger')
MARKS=('clipped_first','gap','abs_max','logit0')


def stream(name):
    if name=='external':
        return external()
    if name=='holdout':
        return holdout()
    return datasets(name)


def rule(features,remaining,mode):
    # No estimator, ground truth, gyro, scale, feedback, or reference result here.
    a,d,peak,logit=features
    if peak>=SAT:
        return 1
    if a<=FLOOR:
        return 2
    if remaining>1 and abs(d)<=NEAR:
        return 3
    if remaining==1 or d<0:
        if mode=='commit':
            return 4
        if mode=='possible' and logit>=LOGIT:
            return 5
    return 0


def determine(raw,remaining,mode):
    """TI-only decision. remaining includes the current opportunity."""
    if (mode not in ('edge','possible','commit') or not 1<=remaining<=10 or raw.shape!=(30,)
        or not np.isfinite(raw).all()):
        raise ValueError('invalid TI data')
    a=min(16.,max(0.,float(raw[0])))
    # At the deadline no other candidate remains. Encode the gap as zero.
    d=a-min(16.,max(0.,float(np.min(raw[1:remaining])))) if remaining>1 else 0.
    features=(a,d,float(np.max(np.abs(raw))),float(raw[10]))
    return rule(features,remaining,mode),features


def predict(sess,x,ti):
    if ti:
        b=np.zeros((1,16,4,16),dtype='f')
        b[:,:,:,1:11]=x
        y=sess.run(None,{'x':b})[0]
        if y.shape!=(1,30,1,4):
            raise ValueError('unexpected TI shape')
        out=y[0,:,0,1].copy()
    else:
        y=sess.run(None,{'x':x})[0]
        if y.shape!=(1,30,1,1):
            raise ValueError('unexpected CPU shape')
        out=y.reshape(30)
    if not np.isfinite(out).all():
        raise ValueError('invalid network output')
    return out


def replay(mode,series,cpu,ti):
    if mode not in MODES:
        raise ValueError('unknown mode')
    n=sum(len(part[1]) for part in series)
    rows=np.empty((n,len(COLS)),dtype='d')
    trace=np.zeros((n,10,len(TRACE)),dtype='<u8')
    marks=np.zeros((n,10,len(MARKS)),dtype='d')
    update=np.zeros(n,dtype='<u8')
    k=0
    clock=time.perf_counter_ns
    first=hashlib.sha256()
    for key,ix,G,Y,T in series:
        policy=Policy(None,mode='adapt')
        for i,index in enumerate(ix):
            if i and key not in POHANG and index-ix[i-1]!=50:
                policy.reset()
            for j in range(10):
                start=clock()
                past=G[i,j:j+20]
                x,s=single(past)
                trigger=0
                signal=(0.,0.,0.,0.)
                ti_ns=guard_ns=cpu_ns=0
                if mode!='cpu':
                    u=clock()
                    raw=predict(ti,x,True)
                    ti_ns=clock()-u
                    if mode!='tidl':
                        u=clock()
                        trigger,signal=determine(raw,10-j,mode)
                        guard_ns=clock()-u
                cpu_used=mode=='cpu' or trigger!=0
                if cpu_used:
                    u=clock()
                    raw=predict(cpu,x,False)
                    cpu_ns=clock()-u
                pred=np.stack([r[0] for r in decode(raw,s)])
                action=policy.step(past,j,prediction=pred)
                elapsed=clock()-start
                trace[k,j]=(elapsed,cpu_ns,ti_ns,guard_ns,int(cpu_used),trigger)
                marks[k,j]=signal
                if j==0:
                    first.update(key.encode())
                    first.update(np.asarray(index,dtype='<i8').tobytes())
                    first.update(x.tobytes())
                if action['state']=='selected':
                    break
            if action['state']!='selected' or action['slot']!=j:
                raise RuntimeError('missing selection')
            # Subsequent calibration gets only the selected value. No label before selection.
            obs=float(Y[i,j])
            u=clock()
            policy.cal.observe(action['estimate'],obs)
            update[k]=clock()-u
            rows[k]=(j,int(action['decision']=='oner'),float(Y[i,0]),obs,float(T[i,j]),
                     action['estimate'],action['upper'],action['prob'])
            k+=1
    if n!=k or not np.isfinite(rows).all():
        raise ValueError('incomplete rows')
    return dict(rows=rows,trace=trace,marks=marks,update=update),first.hexdigest()


def launch(order):
    folder=Path('result-margin-'+order)
    folder.mkdir(exist_ok=False)
    code=Path(__file__).resolve()
    meta={'start':time.time(),'runner':digest(code),'order':order,'numpy':np.__version__,
          'columns':COLS,'trace':TRACE,'mark':MARKS,'first':{},'groups':GROUPS,
          'sources':{s:digest(Path(sys.modules[s].__file__)) for s in
                     ('src.model14','src.policy14','training.eval14','training.extra16','training.cuts16')}}
    cpu,meta['cpu']=open_net('.','cpu',1)
    ti,meta['ti']=open_net('range4','tidl16',1)
    if ti is None or cpu is None:
        raise RuntimeError('missing CPU or TIDL16 session')
    series=list(stream('legacy'))
    for g in series[0][2][:32]:
        x,_=single(g[:20])
        predict(cpu,x,False)
        predict(ti,x,True)
    groups=tuple(GROUPS)
    modes=MODES
    if order=='b':
        groups=groups[::-1]
        modes=modes[::-1]
    for group in groups:
        parts=list(stream(group))
        for _,ix,g,y,t in parts:
            check(ix,g,y,t)
        if sum(len(part[1]) for part in parts)!=GROUPS[group]:
            raise ValueError('different request count')
        for mode in modes:
            data,sig=replay(mode,parts,cpu,ti)
            if meta['first'].setdefault(group,sig)!=sig:
                raise ValueError('unpaired histories')
            np.savez_compressed(folder/f'{group}-{mode}.npz',**data)
            steps=int(data['rows'][:,0].sum())+GROUPS[group]
            print('MARGIN_OK',group,mode,GROUPS[group],steps,int(data['trace'][:,:,4].sum()),flush=True)
    meta['end']=time.time()
    (folder/'info.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('order',choices=('a','b'))
    args=parser.parse_args()
    launch(args.order)
