"""Randomized-order CPU/TIDL16 Doppler benchmark. Not used in live forecasts."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import onnxruntime as ort
from .bulk14 import ROOT, session, scores, inputs, tiles, read, features, transform

def paired():
    with np.load(ROOT/'model/quality11.npz',allow_pickle=False) as z:
        scale=z['scale']
    data=[(v,g) for i in (12,13) for _,_,v,g,_,_ in read(i)]
    lengths=[len(v) for v,g in data]
    n=sum(lengths)
    def prepare():
        return tiles([(transform(features(v,g),scale),None) for v,g in data])
    x=prepare()
    ends=np.cumsum(lengths)[:-1]
    def decide(pred):
        return [int(a.argmin()) for a in np.split(pred,ends)]
    nets={k:session(k) for k in ('cpu','tidl16')}
    reference=decide(scores(nets['cpu'],x)[:n])
    rng=np.random.default_rng(1414)
    result={}
    for name,count in [('score',100),('complete',20)]:
        rows=[]
        orders=np.r_[[0,1,1,0],np.tile([0,1],count//2)]
        rng.shuffle(orders[4:])
        for i,k in enumerate(orders):
            order=['cpu','tidl16'][::(-1 if k else 1)]
            times={}
            for engine in order:
                net=nets[engine]
                start=perf_counter_ns()
                arr=prepare() if name=='complete' else x
                pred=scores(net,arr)[:n]
                middle=perf_counter_ns()
                pick=decide(pred)
                end=perf_counter_ns()
                if pick!=reference:
                    raise ValueError('selections differ')
                times[engine]=((end if name=='complete' else middle)-start)*1.e-6
            if i>=4:
                rows.append(dict(first=order[0],**times))
        a,b=[np.array([r[k] for r in rows]) for k in ('cpu','tidl16')]
        result[name]=dict(n=count,ms=rows,cpu=float(np.median(a)),tidl16=float(np.median(b)),
                          p95_cpu=float(np.percentile(a,95)),p95_tidl16=float(np.percentile(b,95)),
                          faster=int((b<a).sum()),change=float(100*(1-np.median(b)/np.median(a))))
    return dict(windows=len(data),packets=n,decisions=reference,**result)

def profile(out):
    x=tiles(inputs((12,13)))
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    opt.enable_profiling=True
    opt.profile_file_prefix=str(out/'profile-bulk')
    ep='TIDLExecutionProvider'
    engine=ort.InferenceSession(str(ROOT/'model/bulk14.onnx'),sess_options=opt,
        providers=[ep,'CPUExecutionProvider'],provider_options=[dict(artifacts_folder=str(ROOT/'model/bulk14-tidl16'),debug_level=1),{}])
    engine.disable_fallback()
    scores(engine,x)
    obj=json.loads(Path(engine.end_profiling()).read_text())
    trace=[e['args'].get('provider') for e in obj if e['cat']=='Node' and e['name'].endswith('_kernel_time')]
    if trace!=[ep]*len(x):
        raise RuntimeError('unexpected provider trace '+str(trace))
    return trace

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--profile',action='store_true')
    a=p.parse_args()
    if a.profile:
        payload=profile(a.out)
        name='bulk-profile'
    else:
        payload=paired()
        name='bulk-paired'
        for k in ('score','complete'):
            print(k,{n:v for n,v in payload[k].items() if n!='ms'},flush=True)
    (a.out/(name+'.json')).write_text(json.dumps(payload,allow_nan=False)+'\n')
