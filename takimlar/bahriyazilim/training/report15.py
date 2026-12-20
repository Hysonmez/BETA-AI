"""Descriptive paired sensitivity. Resample entire voyages, including their suffixes."""
import json,argparse,csv
from pathlib import Path
import numpy as np
from .compare15 import BASE,TAGS,GROUPS,ROOT,writecsv

def paired(old,new):
    def source(r):return r['source'].removeprefix('suffix-')
    def labels(rows):return [(source(r),r['ix'],r['first']) for r in rows]
    assert labels(old)==labels(new)
    keys=sorted({source(r) for r in old})
    old_y=np.array([r['value'] for r in old])
    new_y=np.array([r['value'] for r in new])
    first=np.array([r['first'] for r in old])
    totals=[]
    for k in keys:
        idx=np.array([source(r)==k for r in old])
        totals.append([first[idx].sum(),(old_y[idx]-new_y[idx]).sum()])
    a=np.asarray(totals)
    draw=np.random.default_rng(1515).integers(len(a),size=(5000,len(a)))
    reps=a[draw].sum(1)
    low,high=np.percentile(100*reps[:,1]/reps[:,0],[2.5,97.5])
    return dict(sources=len(keys),better_sources=int((a[:,1]>0).sum()),gain_diff_pp=float((old_y-new_y).sum()/first.sum()*100),
        p025=float(low),p975=float(high),earlier=sum(x['step']<y['step'] for x,y in zip(new,old)),
        quieter=int((new_y<old_y).sum()),louder=int((new_y>old_y).sum()),same=int((new_y==old_y).sum()),
        last_step=sum(r['step']==9 for r in new),
        late_under_one_ms=sum(r['late'] and r['advised'] and r['delay_ms']<901 for r in new),
        late_at_end=sum(r['step']==9 and r['late'] and r['advised'] for r in new),
        safe_but_held=sum(not r['advised'] and r['ok'] and not r['late'] for r in new))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=ROOT/'run/pred15')
    p.add_argument('--out',type=Path,default=ROOT/'run/compare15')
    a=p.parse_args()
    def read(m):
        raw=json.loads((a.cache/(m+'.json')).read_text())['rows']
        return {k:[r for r in raw if r['group']==k] for k in GROUPS}
    base=read(BASE)
    outcomes=[]
    for tag in (BASE,)+TAGS:
        by=read(tag)
        for k in GROUPS:
            outcomes.append(dict(tag=tag,group=k,**paired(base[k],by[k])))
    writecsv(a.out/'paired.csv',outcomes)
    print('paired',len(outcomes),flush=True)
if __name__=='__main__':main()
