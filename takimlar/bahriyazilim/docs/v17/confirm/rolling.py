"""Causal one-sided calibration for a continuous 100 Hz IMU stream."""
import argparse, csv
from pathlib import Path
import numpy as np
from sensitivity import one,models,dm_stream,waves,ROOT,WEIGHTS,MODES,L
from training.eval14 import datasets

RULES=('fixed','rolling','match')

def upper_bounds(mu,scale,features,res,i):
    # Inputs at observation block i exclude that block's future label.
    # res[k] is known after block k+2 has closed.
    if i-1<30:return np.array([np.inf,np.inf])
    a=max(0,i-1-200)
    b=i-1
    past=res[a:b]
    out=[]
    def bound(v):
        rank=int(np.ceil(.90*(len(v)+1)))-1
        return mu+max(0.,float(np.partition(v,rank)[rank]))*scale
    out.append(bound(past))
    if len(past)<=60:
        out.append(out[0])
    else:
        dist=((features[a:b]-features[i])**2).sum(1)
        closest=np.argsort(dist,kind='stable')[:60]
        out.append(bound(past[closest]))
    return np.asarray(out)


def forecast(h,t,mode,nets):
    # i=0 is the final read of block 7
    target=np.arange(7,len(h)//10-2)
    take=10*(target+1)
    out=[]
    for j in range(0,len(target),1024):
        raw=h[take[j:j+1024,None]+np.arange(-L,0)]
        result=one(raw,mode,nets,10)
        rms=np.sqrt((raw[:,:,:3]**2).sum(2).mean(1))
        out.append(np.c_[result,rms])
    mu,q,p,rms=np.concatenate(out).T
    energy=np.sqrt((h[:len(h)//10*10,:3].reshape(-1,10,3)**2).sum(2).mean(1))
    actual=energy[target+2]
    scale=np.maximum.reduce([mu*.2,q-mu,np.full_like(mu,.10)])
    features=np.log(.1+np.c_[mu,scale,rms])
    r=(actual-mu)/scale
    scores=np.asarray([upper_bounds(mu[i],scale[i],features,r,i) for i in range(len(target))])
    return np.c_[q,scores],mu

def record(dm,wave,mode,nets,group):
    src=waves(wave,group) if group in ('canoe','extra') else dm_stream(dm,group)
    rows=[]
    for k,h,t,ix,y,dt in src:
        if group=='prior':
            x=np.arange(19,len(h)//10-11)
            ph=(x-19)%50
        else:
            x=ix
            ph=np.zeros(len(ix),dtype='i')
        if group=='cal':
            # Reset the calibration memory at the split.
            split=(len(h)//20)*10
            h,t=h[split:],t[split:]
            x=x-split//10
        q,mu=forecast(h,t,mode,nets)
        s=x[:,None]+np.arange(9)-7
        assert s.min()>=0 and s.max()<len(q)
        first=(x[:,None]+2+np.arange(10))*10
        actual=np.sqrt((h[first[:,:,None]+np.arange(10),:3]**2).sum(3).mean(2))
        done=t[first+9]
        timing=done-done[:,:1]
        np.testing.assert_allclose(y,actual[ph==0],atol=2.e-5,rtol=1.e-5)
        np.testing.assert_allclose(dt,timing[ph==0],atol=1.e-5)
        rows.append((np.repeat(k,len(x)),x,ph,q[s],mu[s],actual,timing))
    return tuple(np.concatenate(a) for a in zip(*rows))

def run(mode,dm,wave,weights):
    nets=models(weights,mode)
    summary=[]
    details=[]
    for group in ('cal','prior','seen','canoe','extra'):
        keys,ix,ph,q,mu,y,dt=record(dm,wave,mode,nets,group)
        for a,rule in enumerate(RULES):
            good=q[:,:,a]<=1.5
            ask=good.any(1)
            j=good.argmax(1)
            for p in np.unique(ph):
                use=ph==p
                idx=np.flatnonzero(use&ask)
                target=y[idx,j[idx]]
                delay=dt[idx,j[idx]]
                wrong=target>1.5
                late=delay>.9000001
                possible=((y[use]<=1.5)&(dt[use]<=.9000001)).any(1)
                summary.append(dict(mode=mode,group=group,phase=int(p),rule=rule,
                    n=int(use.sum()),opp=int(sum(possible)),yes=len(idx),correct=int(sum(~wrong&~late)),
                    wrong=int(wrong.sum()),late=int(late.sum())))
                if p==0:print(*summary[-1].values(),flush=True)
                for b in idx:
                    details.append(dict(mode=mode,group=group,phase=int(p),rule=rule,key=keys[b],
                        origin=int(ix[b]),slot=int(j[b]),target=int(ix[b]+j[b]+2),
                        mu=float(mu[b,j[b]]),upper=float(q[b,j[b],a]),actual=float(y[b,j[b]]),delay_ms=float(dt[b,j[b]]*1e3)))
    return summary,details

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('waves',type=Path)
    p.add_argument('--out',type=Path,default=ROOT/'run/sensitivity17')
    p.add_argument('--weights',type=Path,default=WEIGHTS)
    p.add_argument('--mode',choices=MODES,nargs='+',default=['six','gyro'])
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for mode in args.mode:
        r,c=run(mode,args.source,args.waves,args.weights)
        for kind,listing in [('summary',r),('calls',c)]:
            with (args.out/f'roll-{mode}-{kind}.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=listing[0].keys());w.writeheader();w.writerows(listing)
