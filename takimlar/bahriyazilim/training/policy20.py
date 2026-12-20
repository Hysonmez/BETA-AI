"""Lock parameters before running the fixed journeys. Unit of fit is a closed history."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np

def learn(a):
    if a.ndim!=2 or a.shape[1]!=13 or not np.isfinite(a).all():
        raise ValueError('invalid calibration bank')
    speed=a[:,[3,7,10]]
    prob=a[:,[5,9,12]].clip(0,1)
    truth=a[:,2]
    # One convex pool. Regularize against over-reliance on one vessel.
    basis=np.array([[i,j,10-i-j] for i in range(2,7) for j in range(2,9-i)],float)/10
    loss=np.square(prob@basis.T-(truth[:,None]<=1.5)).mean(0)
    score=loss+.001*np.square(basis-1/3).sum(1)
    w=basis[score.argmin()]
    p=prob@w
    m=speed@w
    near=(m<=1.5)&(p>=.5)
    if near.sum()<50:raise RuntimeError('too few candidates for calibration')
    # An empirical margin plus a separate precision constraint. Neither
    # provides a coverage guarantee after distribution shift.
    pad=max(.03,float(np.quantile(truth[near]-m[near],.80,method='higher')))
    grid=[]
    for pc in range(50,96):
        idx=np.flatnonzero((p>=pc/100)&(m+pad<=1.5))
        # First per recording and second. Also inspect the dense series.
        first=np.unique(np.c_[a[idx,0],a[idx,1]//100],axis=0,return_index=True)[1]
        bad=int(sum(truth[idx]>1.5))
        wrong=int(sum(truth[idx[first]]>1.5))
        ok=(len(first)>=8 and len(np.unique(a[idx,0]))>=3 and 20*bad<=len(idx)
            and 10*wrong<=len(first))
        grid.append(dict(pc=pc,n=len(idx),bad=bad,blocks=len(first),wrong=wrong,ok=bool(ok)))
    cut=next((r['pc'] for r in grid if r['ok']),None)
    brier=((prob-(truth[:,None]<=1.5))**2).mean(0)
    policy=dict(weights=w.tolist(),pad=pad,cutoff=cut/100 if cut else None)
    return policy,dict(calibration_rows=len(a),near=int(near.sum()),pool=policy,
        brier=dict(transition=brier[0],hf=brier[1],six=brier[2],mix=loss[score.argmin()]),grid=grid)

def lock(folder):
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    with np.load(folder/'pool.npz',allow_pickle=False) as z:
        a=z['a']
        names=z['names'].tolist()
        if names!=['dm6-1','dm7-1','dm8-1','dm9-1','mild10','mild11','canoe21-11-31','canoe21-14-08']:
            raise ValueError('calibration split')
    p,report=learn(a)
    digest=sha(folder/'transition.onnx')
    if digest!=json.loads((folder/'fit.json').read_text())['sha256']:raise ValueError('wrong network')
    (folder/'policy.json').write_text(json.dumps(dict(**p,sha256=digest),indent=2)+'\n')
    (folder/'calibration.json').write_text(json.dumps(dict(names=names,**report),indent=2)+'\n')
    print(p,report['brier'],report['grid'][:9])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    lock(p.parse_args().folder)
