"""First-step archive timings. Run from a standalone bundle. No online control."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import onnxruntime as ort

from pack_ti16 import SIZES,pack,unpack


def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def import_examples(path):
    """Use exclusively data already present in a STABIL team copy."""
    from training.bench14 import batch
    from training.eval14 import datasets
    from src.model14 import encode
    x345=encode(batch())[0]
    z=encode(np.concatenate([g[:,:20] for _,_,g,_,_ in datasets('legacy')]))[0]
    if x345.shape!=(345,16,4,10) or z.shape!=(3286,16,4,10):
        raise ValueError('unexpected sample count')
    np.save(path,np.concatenate((x345,z)))


def open_net(work,engine,b,host=False,threads=1):
    folder=Path(work).resolve()/f'a{b}'
    ti=engine in ('tidl8','tidl16')
    model=folder/('model.onnx' if ti else 'cpu.onnx')
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=threads
    opt.inter_op_num_threads=1
    eps=['CPUExecutionProvider']
    config=[{}]
    meta={'runtime':ort.__version__,'engine':engine,'model':digest(model),
          'threads':threads,'machine':platform.machine(),'batch':b}
    if ti:
        art=folder/engine
        meta['artifacts']={p.name:digest(p) for p in sorted(art.glob('*.bin'))}
        if len(meta['artifacts'])!=2:
            raise ValueError('TI subgraph missing')
        opts=dict(artifacts_folder=str(art),debug_level=0)
        if host:
            opts.update(tidl_tools_path=os.environ['TIDL_TOOLS_PATH'])
        eps.insert(0,'TIDLExecutionProvider')
        config.insert(0,opts)
    if eps[0] not in ort.get_available_providers():
        raise RuntimeError('provider missing')
    t0=time.perf_counter_ns()
    session=ort.InferenceSession(str(model),sess_options=opt,providers=eps,provider_options=config)
    session.disable_fallback()
    meta['startup_ms']=(time.perf_counter_ns()-t0)/1e6
    if session.get_providers()[0]!=eps[0]:
        raise RuntimeError('unintended fallback')
    return session,meta


def dispatch(sess,x,b,tiled):
    clock=time.perf_counter_ns
    t0=clock()
    n=len(x)
    if tiled:
        blocks=pack(x,b)[:,None]
    else:
        if (x.ndim!=4 or x.shape[1:]!=(16,4,10) or x.dtype!=np.float32 or not len(x)
                or not np.isfinite(x).all()):
            raise ValueError('bad archive data')
        if n%b:
            x=np.pad(x,((0,-n%b),(0,0),(0,0),(0,0)))
        blocks=x.reshape(-1,b,16,4,10)
    t1=clock()
    # The entire archive output is consumed. There are no borrowed ORT buffers.
    pred=[sess.run(None,{'x':v})[0] for v in blocks]
    t2=clock()
    y=np.concatenate(pred)
    a=unpack(y,n) if tiled else y.reshape(-1,30)[:n].copy()
    if a.shape!=(n,30) or not np.isfinite(a).all():
        raise ValueError('bad output')
    t3=clock()
    return a,dict(pack_ms=(t1-t0)*1e-6,infer_ms=(t2-t1)*1e-6,
                  unpack_ms=(t3-t2)*1e-6,total_ms=(t3-t0)*1e-6)


def evaluate(work,xfile,out,engine,b,host=False,threads=1,runs=1):
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    z=np.load(xfile,allow_pickle=False)
    if z.shape!=(3631,16,4,10):
        raise ValueError('bad count')
    check,x=z[:345],z[345:]
    sess,meta=open_net(work,engine,b,host,threads)
    tiled=engine!='cpu'
    meta.update(input_sha256=digest(xfile),count=len(x),test_count=len(check),
                batches=(len(x)+b-1)//b,blank_rows=(-len(x))%b)
    dispatch(sess,check[:max(b,32)],b,tiled)
    gold,_=dispatch(sess,check,b,tiled)
    rows=[]
    first=None
    max_err=0.
    for index in range(runs):
        y,t=dispatch(sess,x,b,tiled)
        if first is None:
            first=y
        max_err=max(max_err,float(abs(first-y).max()))
        rows.append(t)
    check_repeat,_=dispatch(sess,check[::-1],b,tiled)
    meta.update(times=rows,repeat_count=runs,repeat_max=max_err if runs>1 else None,
                reverse_max=float(abs(check_repeat[::-1]-gold).max()),
                distinct=int(len(np.unique(gold,axis=0))))
    tag=f'{engine}-{b}-{threads}'
    np.savez_compressed(out/(tag+'.npz'),check=gold,main=first)
    (out/(tag+'.json')).write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('ARCHIVE_OK',tag,'distinct',meta['distinct'],'reverse',meta['reverse_max'],
          'ms',round(float(np.median([r['total_ms'] for r in rows])),2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--import-data',action='store_true')
    p.add_argument('--work',default='.')
    p.add_argument('--xfile',default='full.npy')
    p.add_argument('--out',default='out')
    p.add_argument('--engine',choices=['cpu','tidl16','tidl8'],default='cpu')
    p.add_argument('--b',choices=SIZES,type=int,default=1)
    p.add_argument('--host',action='store_true')
    p.add_argument('--threads',choices=[1,2,4],type=int,default=1)
    p.add_argument('--runs',type=int,default=1)
    args=p.parse_args()
    make=args.import_data
    del args.import_data
    if make:import_examples(args.xfile)
    else:evaluate(**vars(args))
