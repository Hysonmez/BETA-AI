"""One-hidden-layer time series regressor. Synthetic data only, separate train/test seeds."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ongoru import features,estimate,weights
from yuzey import SurfaceTracker


def series(seed,n,variable=False):
    rng=np.random.default_rng(seed)
    t=np.arange(-50,151)/5
    gap=rng.uniform(.4,5.9,(n,1))
    speed=rng.uniform(.08,.47,(n,1))
    acc=rng.uniform(-.028,.028,(n,1))
    acc[::4]=0
    rate=np.clip(speed+acc*t,0,.62)
    # A subset stop regardless of the preceding slope. This cannot be inferred perfectly.
    stop=rng.uniform(1,18,(n,1))
    rate[(rng.random((n,1))<.14)&(t>=stop)]=0
    if variable:
        # Interrupted pours, pump changes and ripples. Future schedules are hidden.
        pace=rng.uniform(.12,.5,(n,1))
        period=rng.uniform(7,24,(n,1))
        phase=rng.uniform(0,1,(n,1))
        duty=rng.uniform(.46,.92,(n,1))
        rate=pace*(((t/period+phase)%1)<duty)
        rate*=rng.uniform(.7,1.25,(n,1))
        rate[(rng.random((n,1))<.12)&(t>=stop)]=0
    level=np.cumsum(rate,axis=1)/5
    level+=12-gap-level[:,50:51]
    future=level[:,51:]>=12
    eta=np.where(future.any(1),(future.argmax(1)+1)/5,30.)
    hist=level[:,:51]+rng.normal(size=(n,51))*rng.uniform(.006,.075,(n,1))
    hist+=rng.uniform(0,.14,(n,1))*np.sin(t[:51]*rng.uniform(1.,5.,(n,1))+rng.uniform(0,6.28,(n,1)))
    if variable:
        hist+=rng.uniform(.03,.22,(n,1))*np.sin(t[:51]*rng.uniform(1.,3.,(n,1))+rng.uniform(0,6.28,(n,1)))
        hist=np.stack([np.median(hist[:,max(0,j-3):j+1],axis=1) for j in range(51)],axis=1)
    return hist,eta,future.any(1)


def train(output):
    rng=np.random.default_rng(71)
    h,eta,seen=[np.concatenate(pair) for pair in zip(series(6031,12000),series(6083,16000,True))]
    x=features(h,12)
    y=np.column_stack((eta/20,eta<=15))
    params=[rng.normal(0,.22,(14,48)),np.zeros(48),rng.normal(0,.12,(48,2)),np.zeros(2)]
    m=[np.zeros_like(p) for p in params]
    v=[p.copy() for p in m]
    step=0
    for epoch in range(80):
        for ix in np.array_split(rng.permutation(len(x)),60):
            step+=1
            a=x[ix]
            w,b,u,c=params
            z=np.tanh(a@w+b)
            e=(z@u+c-y[ix])/len(ix)
            e[:,0]=np.clip(e[:,0],-.14/len(ix),.14/len(ix))*np.where(seen[ix],1,.08)
            dh=(e@u.T)*(1-z*z)
            for j,g in enumerate((a.T@dh,dh.sum(0),z.T@e,e.sum(0))):
                m[j]=.9*m[j]+.1*g
                v[j]=.999*v[j]+.001*g*g
                params[j]-=.003*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
    with Path(output).open('x') as f:
        json.dump([a.tolist() for a in params],f,allow_nan=False)


def validate(variable=False):
    h,eta,seen=series(80518 if variable else 80517,800,variable)
    x=features(h,12)
    y=estimate(x,weights())
    old=[];new=[];actual=[];miss=[0,0];fal=[0,0];eligible=0
    for i,row in enumerate(h):
        tr=SurfaceTracker(12)
        for k,z in enumerate(row):
            r=tr.update(k/5,float(z))
        if r['state'] not in ('near','rising') or r['eta'] is None or not .08<=x[i,10]<=1.2 or not 0<12-row[-1]<=6:
            continue
        eligible+=1
        for j,near in enumerate((r['eta']<=15,y[i,1]>=.5)):
            if eta[i]<=15 and not near:miss[j]+=1
            if eta[i]>15 and near:fal[j]+=1
        if seen[i]:
            old.append(min(r['eta'],30))
            new.append(np.clip(y[i,0]*20,0,30))
            actual.append(eta[i])
    return dict(total=len(h),common=eligible,crossings=len(old),missed15=miss,false15=fal,
                mae_s=[round(float(np.abs(np.array(v)-actual).mean()),4) for v in (old,new)])


if __name__=='__main__':
    if len(sys.argv)==2:train(sys.argv[1])
    else:print(json.dumps([validate(),validate(True)],indent=2))
