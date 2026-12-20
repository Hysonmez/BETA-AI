"""Exploratory only: angular excursion over a 100 ms exposure from archived reference quaternions."""
import json, numpy as np
from training.external09 import ROOT,read,blocks
from src.evaluate09 import mean_change

def orientation(t,gt):
    i=np.searchsorted(gt[:,-1],t)
    if not 0<i<len(gt):return
    ts=gt[i-1:i+1,-1]
    if ts[1]-ts[0]>.2:return
    a,b=gt[i-1:i+1,6:10]
    if abs(np.linalg.norm(a)-1)>.01 or abs(np.linalg.norm(b)-1)>.01:raise ValueError('quaternion')
    if a@b<0:b=-b
    frac=(t-ts[0])/(ts[1]-ts[0])
    q=a*(1-frac)+b*frac
    return q/np.linalg.norm(q)
def arc(t,gt):
    p,q=orientation(t-.05,gt),orientation(t+.05,gt)
    if p is None or q is None:return None
    return float(np.rad2deg(2*np.arccos(np.clip(abs(p@q),0,1))))
def assess(a,b):
    a,b=map(np.asarray,(a,b))
    return dict(n=len(a),first=float(a.mean()),selected=float(b.mean()),gain=mean_change(a,b),
                better=int(sum(a>b)),same=int(sum(a==b)),worse=int(sum(a<b)))
def main():
    records=json.loads((ROOT/'docs/external09.json').read_text())['rows']
    rows=[]
    for i in range(1,6):
        gt=read(i,'ground_truth')
        _,centers,_,_=blocks(read(i,'imu1'))
        with np.load(ROOT/'data'/f'dm09-{i}.npz') as d:ix=d['ix']
        for r in records:
            if r['trip']!=i:continue
            start=ix[r['index']]+2
            a={k:arc(centers[start+r[k]['slot']],gt) for k in ['now','gru','observed','v08']}
            if None not in a.values():rows.append(dict(trip=i,index=r['index'],**a))
    results=dict(excluded=len(records)-len(rows),rows=rows)
    for k in ('gru','observed','v08'):
        results[k]=assess([r['now'] for r in rows],[r[k] for r in rows])
    results['trips']=[assess([r['now'] for r in rows if r['trip']==i],[r['gru'] for r in rows if r['trip']==i]) for i in range(1,6)]
    print(results['gru'],results['excluded'])
    (ROOT/'docs/angle09.json').write_text(json.dumps(results,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
