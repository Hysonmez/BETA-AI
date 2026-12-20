"""Exploratory, tie-aware archive replay. Stage one scores cannot select future times."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

import numpy as np

from archive_ti16 import digest, dispatch, open_net


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def guard(scores,tol):
    """Indices needing a CPU recomputation, using TI scores alone."""
    if scores.ndim!=2 or scores.shape[1]!=30 or not np.isfinite(scores).all() or not np.isfinite(tol) or tol<0:
        raise ValueError('invalid ranking')
    first=np.partition(scores[:,:10],1,axis=1)[:,:2]
    return np.flatnonzero(first[:,1]-first[:,0]<=tol)


def tolerance(check):
    # Estimate resolution on a separate engineering batch only.
    levels=np.unique(check[:,:10])
    if len(levels)<2 or not np.isfinite(levels).all():
        raise ValueError('degenerate TI scores')
    return float(np.min(np.diff(levels)))*2.01


def forward(ti,cpu,x,b,tol):
    tic=time.perf_counter_ns
    t0=tic()
    y,_=dispatch(ti,x,b,True)
    t1=tic()
    idx=guard(y,tol)
    t2=tic()
    if len(idx):
        y[idx],_=dispatch(cpu,x[idx],16,False)
    t3=tic()
    return y,idx,dict(primary_ms=(t1-t0)/1e6,rank_ms=(t2-t1)/1e6,recheck_ms=(t3-t2)/1e6,total_ms=(t3-t0)/1e6)


def run(root,b,order):
    raw=np.load('full.npy',allow_pickle=False)
    if raw.shape!=(3631,16,4,10):
        raise ValueError('unexpected data shape')
    check,x=raw[:345],raw[345:]
    cpu,base=open_net('.','cpu',16)
    ti,meta=open_net('.','tidl16',b)
    dispatch(cpu,check[:32],16,False)
    dispatch(ti,check[:b],b,True)
    snap,_=dispatch(ti,check,b,True)
    tol=tolerance(snap)
    mode=[('ties',0.),('near',tol)]
    if order=='b':
        mode.reverse()
    summary={}
    arrays={}
    for name,r in mode:
        y0,ids,_=forward(ti,cpu,check,b,r)
        totals=[]
        for t in range(3):
            y,mask,times=forward(ti,cpu,x,b,r)
            if t and not (np.array_equal(first,y) and np.array_equal(index,mask)):
                raise RuntimeError('repeat mismatch')
            first,index=y,mask
            totals.append(times)
        arrays.update({name+'_check':y0,name+'_check_ids':ids,name+'_main':first,name+'_main_ids':index})
        summary[name]=dict(tol=r,check_rows=len(ids),cpu_rows=len(index),times=totals)
        print('GUARD_OK',b,name,len(ids),len(index),[round(v['total_ms'],1) for v in totals],flush=True)
    np.savez_compressed(root/f'a{b}.npz',**arrays)
    info=dict(ti=meta,cpu=base,sha256=digest('full.npy'),results=summary)
    (root/f'a{b}.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


def launch(order):
    os.chdir(Path(__file__).resolve().parent)
    os.umask(0o077)
    subprocess.run(['sha256sum','-c','sha256.txt'],check=True,stdout=subprocess.DEVNULL)
    root=Path('result-guard-'+order)
    root.mkdir()
    (root/'start').write_text(now()+'\n')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for b in ((16,32,96) if order!='b' else (96,32,16)):
        log=root/f'a{b}.log'
        with log.open('w') as f:
            ret=subprocess.run([sys.executable,'-B','guard_ti16.py',order,'--size',str(b)],
                               env=env,stdout=f,stderr=subprocess.STDOUT)
        lines=log.read_text(errors='replace')
        if ret.returncode or not re.search(r'Offloaded Nodes\s*-\s*10,\s*Total Nodes\s*-\s*10',lines):
            raise RuntimeError('check '+str(log))
        for line in lines.splitlines():
            if 'GUARD_OK' in line or 'Offloaded Nodes' in line:
                print(line,flush=True)
    (root/'end').write_text(now()+'\n')
    with tarfile.open(str(root)+'.tgz','w:gz') as f:
        for item in sorted(root.iterdir()):
            f.add(item)
    print('RESULT',str(root)+'.tgz',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('order',choices=('a','b','test'))
    p.add_argument('--size',type=int,choices=(16,32,96))
    args=p.parse_args()
    if args.size is None:
        launch(args.order)
    else:
        run(Path('result-guard-'+args.order),args.size,args.order)
