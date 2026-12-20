"""Identical single-history timings. No profiling overhead in the timed section."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import onnxruntime as ort
import numpy as np
from src.model14 import ROOT,Net,encode,single,decode
from src.policy14 import Policy
from src.predict09 import Candidate
from .eval14 import datasets

def batch():
    # All first steps of the prior H2OmniX requests, then every fifth fresh CANOE.
    return np.concatenate([g[:,:20] for _,_,g,_,_ in datasets('prior')]+
                          [g[::5,:20] for _,_,g,_,_ in datasets('fresh')]).astype('f')

def summary(times):
    return dict(zip(('median','p95','p99','maximum'),np.percentile(times,(50,95,99,100),axis=0).tolist()))

def run(engine,out,profile):
    out.mkdir(parents=True,exist_ok=True)
    g=batch()
    x,s=encode(g)
    native=hashlib.sha256(x.tobytes()).hexdigest()
    net=Net(engine,profile=out/'trace' if profile else None)
    data=dict(engine=engine,n=len(g),provider=net.provider,ort=ort.__version__,input=native,
              model=hashlib.sha256((ROOT/'model/wave14.onnx').read_bytes()).hexdigest())
    if profile:
        for v in x:
            net.infer(v[None])
        path=Path(net.net.end_profiling())
        events=json.loads(path.read_text())
        ops={}
        for e in events:
            if e.get('cat')=='Node' and e['name'].endswith('_kernel_time'):
                a=e['args']
                k=' / '.join((a.get('provider','?'),a.get('op_name','?'),e['name']))
                ops[k]=ops.get(k,0)+1
        data['nodes']=ops
        if not ops or not all(k.startswith(net.provider+' / ') and v==len(g) for k,v in ops.items()):
            raise RuntimeError('unexpected kernels '+str(ops))
        name='profile'
    else:
        app=Policy(net,Candidate())
        for v in g[:32]:
            app.evaluate(v,0)
            app.reset()
        clock=time.perf_counter_ns
        rows=[]
        raw=[]
        for i,v in enumerate(g):
            t0=clock()
            f,scale=single(v)
            t1=clock()
            a=net.infer(f)
            t2=clock()
            pred=np.stack([z[0] for z in decode(a,scale)])
            t3=clock()
            r=app.step(v,0,pred)
            t4=clock()
            app.reset()
            u=clock()
            ref,sc=encode(v[None])
            stop=clock()
            if not (np.array_equal(f,ref) and scale==sc[0,0]):
                raise RuntimeError('preprocessing mismatch')
            rows.append([t1-t0,t2-t1,t3-t2,t3-t0,t4-t0,stop-u])
            raw.append(a.copy())
        raw=np.stack(raw)
        times=np.array(rows)*1.e-6
        names=['prepare','infer','decode','cnn','hybrid_step','general_prepare']
        data['times_ms']={k:summary(v) for k,v in zip(names,times.T)}
        np.savez_compressed(out/'raw.npz',raw=raw,times_ms=times)
        name='bench'
    (out/(name+'.json')).write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    print(data)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('engine',choices=('cpu','tidl16','tidl8'))
    p.add_argument('out',type=Path)
    p.add_argument('--profile',action='store_true')
    a=p.parse_args()
    run(a.engine,a.out,a.profile)
