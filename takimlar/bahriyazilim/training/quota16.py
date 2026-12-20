"""Post hoc, offline, equal number of approvals. Never used to set live thresholds."""
from pathlib import Path
import argparse,csv
import numpy as np
from .fast16 import cases, scores, session, decide, DOC

def ranked(z):
    """For each request, retain the actual FIRST accepted slot. Rank only across requests."""
    chosen=decide(z)
    at=np.flatnonzero(chosen>=0)
    upper=z[at,chosen[at],1]
    # Do not revise a decision based on a later, possibly calmer, slot.
    return at[np.argsort(upper,kind='stable')],chosen

def pairs(values,y,t,group):
    table={k:ranked(v) for k,v in values.items()}
    n=min(len(a[0]) for a in table.values())
    for q in sorted(set([n,int(n*.75),int(n*.5),int(n*.25)])):
        for k,(order,j) in table.items():
            ix=order[:q]
            s=j[ix]
            a=y[ix,s]
            b=t[ix,s]
            wrong=a>1.5
            late=b>.9000001
            yield dict(group=group,mode=k,n=len(y),quota=q,wrong=int(wrong.sum()),late=int(late.sum()),
                       correct=int((~(wrong|late)).sum()),rms='' if q==0 else round(float(a.mean()),5))

def run():
    names=('coarse','fast')
    nets={k:[session(f'v16/{k}-{seed}.onnx') for seed in (1611,1612)] for k in names}
    for tag in ('prior','seen','holdout','extra'):
        rows=list(cases(tag))
        g,y,t=[np.concatenate(v) for v in list(zip(*rows))[1:]]
        preds={k:scores(nets[k],g,k=='coarse') for k in names}
        yield from pairs(preds,y,t,tag)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DOC/'quota.csv')
    rows=list(run())
    with parser.parse_args().out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
