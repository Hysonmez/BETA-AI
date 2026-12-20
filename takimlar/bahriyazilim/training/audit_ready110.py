"""One validation slice, model-only. Timing and hardware are evaluated separately."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .cal_ready110 import verify,pool,counts
from src.ready110 import Predictor,DOC


def interval(w,n):
    # Descriptive Wilson interval for the fraction wrong, not an IID claim.
    if not n:
        return None
    z=1.959963984540054
    a=w/n
    m=a+z*z/(2*n)
    d=z*np.sqrt((a*(1-a)+z*z/(4*n))/n)
    return [float(max(0.,(m-d)/(1+z*z/n))),float(min(1.,(m+d)/(1+z*z/n)))]


def run(dm,follow,dest):
    from src.confirm17 import Predictor as Previous
    verify()
    model=Predictor()
    old=Previous()
    durations=[]
    results={}
    segments={}
    for group,key,x,y in pool(dm,follow,True):
        table=[]
        for row in x:
            start=time.perf_counter_ns()
            z=model.infer(row)
            durations.append((time.perf_counter_ns()-start)*1.e-6)
            table.append((z['offer'],z['watch'],old.infer(row[-80:],2).strict))
        for name,flag in zip(('offer','watch','confirm17_head'),np.asarray(table).T):
            item=counts(flag,y)
            segments[key+'.'+name]=item
            for part in ('all',group):
                r=results.setdefault(part+'.'+name,dict.fromkeys(item,0))
                for k,v in item.items():
                    r[k]+=v
    for row in results.values():
        row['distinct_error_interval']=interval(row['errors'],row['distinct'])
    rec=dict(groups=results,records=segments,host_ms=dict(zip(('p50','p95','p99','max'),
                                              np.percentile(durations,[50,95,99,100]))))
    dest.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    print(json.dumps(rec['groups'],indent=1),rec['host_ms'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dm',type=Path)
    p.add_argument('follow',type=Path)
    p.add_argument('--out',type=Path,default=DOC/'audit.json')
    a=p.parse_args()
    run(a.dm,a.follow,a.out)
