"""Optional offline ranking experiment. Never overwrite the deployment weights."""
import argparse
from pathlib import Path
import numpy as np
from src.task import ROOT
from src.quality11 import transform
from .folds11 import DEV,examples,split

SEEDS=tuple(range(1100,1105))

def restrict(x,without_xy):
    # Keep vertical velocity and gyro only. Both signs of all XY terms are masked.
    if not without_xy:
        return x
    z=x.copy()
    z[:,:20]=0
    z[:,24:44]=0
    return z

def train(x,y,n,seed):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(48,32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20)
    # Every unordered pair within a complete window. Each window carries weight one.
    pairs=[]
    for count in np.unique(n):
        i,j=np.triu_indices(count,1)
        starts=(n.cumsum()-n)[n==count,None]
        pairs.append(np.column_stack(((starts+i).ravel(),(starts+j).ravel(),
                                     np.full(len(starts)*len(i),1./len(i)))))
    pairs=np.concatenate(pairs)
    a,b=torch.tensor(pairs[:,:2].T,dtype=torch.long)
    w=torch.tensor(pairs[:,2],dtype=torch.float32)
    w=w/w.mean()
    u=torch.from_numpy(x)
    labels=torch.tensor(np.log1p(y*10),dtype=torch.float32)
    delta=labels[a]-labels[b]
    target=torch.sigmoid(delta/.15)
    for epoch in range(20):
        for k in torch.randperm(len(a)).split(2048):
            # A soft pairwise target gives less weight to indistinguishable packets.
            p=net(u[torch.cat((a[k],b[k]))]).flatten()
            left,right=p.chunk(2)
            loss=nn.functional.binary_cross_entropy_with_logits((left-right)/.15,target[k],reduction='none')
            opt.zero_grad()
            (loss*w[k]).mean().backward()
            opt.step()
        schedule.step()
    return [v.detach().numpy() for v in net.parameters()]

def run(out):
    cache={i:examples(i) for i in DEV}
    out.mkdir(parents=True,exist_ok=False)
    for held in DEV:
        ids=split(held)
        entries=[row for i in ids for row in cache[i]]
        x,y,_=zip(*entries)
        n=np.array([len(e) for e in y])
        x,y=np.concatenate(x),np.concatenate(y)
        scale=np.maximum(.0001,np.sqrt(np.mean(x**2,axis=0)))
        with np.load(ROOT/'docs/juri/folds11'/f'fold-{held}.npz') as orig:
            np.testing.assert_allclose(scale,orig['scale'],rtol=1e-5)
        z=transform(x,scale)
        weights=dict(train=ids,scale=scale,seeds=SEEDS)
        for name in ('rank','no_xy'):
            params=[train(restrict(z,name=='no_xy'),y,n,seed) for seed in SEEDS]
            weights.update({name+str(k):np.stack(ws) for k,ws in enumerate(zip(*params))})
        np.savez_compressed(out/f'rank-{held}.npz',**weights)
        print('held',held,'windows',len(n),'packets',len(y),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'run/ranks13')
    a=p.parse_args()
    run(a.out)
