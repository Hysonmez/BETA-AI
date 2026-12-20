"""Exploratory out-of-voyage fit. Never use, save over, or calibrate the submission model."""
import json
import numpy as np
from src.task import ROOT
from src.quality11 import features, transform
from .buffers11 import windows
from .score11 import read

DEV=tuple(range(1,12))

def split(held):
    if held not in DEV:
        raise ValueError("only development trips")
    return [i for i in DEV if i!=held]

def examples(i):
    if i not in DEV:
        raise ValueError('held-out evaluation data')
    data=[]
    for _,entry in windows(i,1.):
        if entry is None:
            continue
        t,v,r,y=entry
        if len(y)>=2 and (y>=0).all():
            data.append((features(v,r),y,float(np.median(np.linalg.norm(v[:,:2],axis=1)))))
    return data

def train(x,y,n):
    import torch
    from torch import nn
    torch.manual_seed(1100)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    net=nn.Sequential(nn.Linear(48,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30)
    u=torch.from_numpy(x)
    v=torch.tensor(np.log1p(y*10.),dtype=torch.float32)
    start=np.cumsum(n)-n
    right=np.concatenate([np.roll(np.arange(i,i+c),-1) for i,c in zip(start,n)])
    wt=np.repeat(1./n,n)
    w=torch.tensor(wt/wt.mean(),dtype=torch.float32)
    def loss(a,b):
        return nn.functional.smooth_l1_loss(a,b,beta=.18,reduction='none')
    for epoch in range(30):
        for j in torch.randperm(len(y)).split(512):
            k=right[j.numpy()]
            b=net(u[j]).flatten()
            c=net(u[k]).flatten()
            error=((loss(b,v[j])+1.5*loss(b-c,v[j]-v[k]))*w[j]).mean()
            opt.zero_grad()
            error.backward()
            opt.step()
        sched.step()
    def apply(a):
        with torch.no_grad():
            return net(torch.from_numpy(a)).flatten().numpy()
    return apply,[w.detach().cpu().numpy() for w in net.parameters()]

def mask_gyro(x):
    out=x.copy()
    out[:,[22,23,46,47]]=0.
    return out

def fold(held,cache):
    ids=split(held)
    raw=[e for i in ids for e in cache[i]]
    x,y,med=zip(*raw)
    n=np.array([len(a) for a in y])
    cut=float(np.median(med))
    x,y=np.concatenate(x),np.concatenate(y)
    scale=np.maximum(.0001,np.sqrt(np.mean(x**2,axis=0)))
    x=transform(x,scale)
    a=np.column_stack([x,np.ones(len(y))])
    wt=np.repeat(1./n,n)
    coef=np.linalg.solve((a.T*wt)@a+np.eye(49),(a.T*wt)@np.log1p(10*y))
    full,par=train(x,y,n)
    ablated,nogyro=train(mask_gyro(x),y,n)
    # Immutable audit copies. Not used for inference on the board or any later fit.
    np.savez_compressed(ROOT/'run/folds11'/f'fold-{held}.npz',scale=scale,coef=coef,
                        train=np.array(ids),cut=cut,
                        **{f'w{j}':v for j,v in enumerate(par+nogyro)})
    choices=[]
    for ix,t,v,r,error,total in read(held):
        z=transform(features(v,r),scale)
        pos=np.linalg.norm(v[:,:2],axis=1)
        idx=dict(first=0,last=len(t)-1,slow=int(pos.argmin()),quiet=int(r.argmin()),
                 median=int(np.linalg.norm(v[:,:2]-np.median(v[:,:2],axis=0),axis=1).argmin()),
                 linear=int((z@coef[:-1]).argmin()),without_gyro=int(ablated(mask_gyro(z)).argmin()),
                 neural=int(full(z).argmin()))
        choices.append(dict(ix=ix,idx=idx))
    return dict(held=held,train=ids,windows=len(n),packets=len(y),cut=cut,requests=total,choices=choices)

if __name__=='__main__':
    cache={i:examples(i) for i in DEV}
    print('windows',sum(map(len,cache.values())),flush=True)
    out=ROOT/'run/folds11'
    out.mkdir(exist_ok=True,parents=True)
    for i in DEV:
        f=fold(i,cache)
        (out/f'fold-{i}.json').write_text(json.dumps(f,allow_nan=False)+'\n')
        print(i,f['windows'],len(f['choices']),flush=True)
