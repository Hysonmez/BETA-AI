"""Measure both complete batch pipelines. Warmups excluded, no reads or I/O timed."""
import hashlib,json,sys
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from .bulk14 import ROOT,session,scores,tiles,read,features,transform
from src.bulk14 import extract,best

def run(engines=('cpu','tidl16')):
    with np.load(ROOT/'model/quality11.npz',allow_pickle=False) as z:
        scale=z['scale']
    data=[(v,g) for i in (12,13) for _,_,v,g,_,_ in read(i)]
    lengths=[len(v) for v,g in data]
    n=sum(lengths)
    ends=np.cumsum(lengths)[:-1]
    def before():
        return tiles([(transform(features(v,g),scale),None) for v,g in data])
    def after():
        return tiles([(extract(data,scale),None)])
    x=before()
    np.testing.assert_array_equal(x,after())
    nets={k:session(k) for k in engines}
    ref=best(scores(nets['cpu'],x)[:n],lengths)
    # Compare the old and optimized complete paths on both backends in balanced random order.
    rng=np.random.default_rng(1414)
    rows=[]
    for phase in ('all','fast'):
        count=12 if phase=='all' else 60
        for i in range(count+2):
            methods=[k+'-new' for k in engines]
            if phase=='all':
                methods += [k+'-old' for k in engines]
            rng.shuffle(methods)
            for method in methods:
                engine,mode=method.split('-')
                net=nets[engine]
                a=perf_counter_ns()
                arr=after() if mode=='new' else before()
                b=perf_counter_ns()
                values=scores(net,arr)[:n]
                c=perf_counter_ns()
                pick=best(values,lengths) if mode=='new' else [int(q.argmin()) for q in np.split(values,ends)]
                d=perf_counter_ns()
                if pick!=ref or not np.array_equal(arr,x):
                    raise ValueError('validity check failed')
                if i>=2:
                    rows.append(dict(phase=phase,id=i-2,method=method,prepare=(b-a)*1.e-6,
                                     score=(c-b)*1.e-6,pick=(d-c)*1.e-6,total=(d-a)*1.e-6))
    result=dict(n=len(data),packets=n,input=hashlib.sha256(x.tobytes()).hexdigest(),choices=ref,rows=rows)
    for phase in ('all','fast'):
        part=[r for r in rows if r['phase']==phase]
        summary={}
        for m in sorted(set(v['method'] for v in part)):
            q=[r for r in part if r['method']==m]
            summary[m]={k:float(np.median([s[k] for s in q])) for k in ('prepare','score','pick','total')}
            summary[m]['p95']=float(np.percentile([s['total'] for s in q],95))
        result[phase]=summary
        print(phase,summary,flush=True)
    return result

if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps(run(),allow_nan=False)+'\n')
