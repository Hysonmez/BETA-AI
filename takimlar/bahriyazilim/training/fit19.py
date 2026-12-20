"""Train the gate on fit trajectories, the independent error model on dev.
The two models have no shared learned parameters. Calibration is a separate step.
"""
from pathlib import Path
import argparse, json, hashlib
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from src.fusion19 import MODEL,DOC,WEIGHTS,inputs,dense,risk_inputs

def load(folder,part):
    with np.load(folder/(part+'.npz'),allow_pickle=False) as a:
        x,p,_=inputs(a['g'],a['z'])
        y=a['y'].astype('d')
        fam=a['f']
        counts=dict(zip(np.unique(a['keys']),map(int,np.unique(a['keys'],return_counts=True)[1])))
        weights=np.sqrt(len(y)/np.bincount(fam)[fam])
        return x,p,y,weights/weights.mean(),counts

def learn(params,x,p,y,w,name,width,epochs,seed):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    mean,std=x.mean(0),np.maximum(.04,x.std(0))
    batch=[torch.tensor(r,dtype=torch.float32) for r in (((x-mean)/std).clip(-5,5),p,y,w)]
    net=nn.Sequential(nn.Linear(len(mean),width),nn.Tanh(),nn.Linear(width,3 if name=='gate' else 2))
    optim=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.025)
    for epoch in range(epochs):
        for i in torch.randperm(len(y)).split(512):
            xx,pp,yy,ww=(t[i] for t in batch)
            z=net(xx)
            if name=='gate':
                prob=z.softmax(-1)
                m=(prob*pp).sum(-1)
                loss=(torch.log(.25+m)-torch.log(.25+yy)).abs()+.0015*(prob*torch.log(prob+1e-8)).sum(-1)
            else:
                risk=F.binary_cross_entropy_with_logits(z[:,0],(yy>1.5).float(),reduction='none')
                rel=((yy-pp).abs()/(pp+.25)).clamp(max=2)
                err=F.softplus(z[:,1])
                loss=risk+2*(err-rel).square()
            optim.zero_grad()
            (loss*ww).mean().backward()
            optim.step()
    a,b,c,d=[v.detach().numpy().astype('d') for v in net.parameters()]
    for k,v in dict(mean=mean,std=std,w1=a.T,b1=b,w2=c.T,b2=d).items():
        params[name+'_'+k]=v
    return int(sum(t.numel() for t in net.parameters()))

def fit(folder):
    params={}
    x,p,y,w,train=load(folder,'fit')
    n=learn(params,x,p,y,w,'gate',32,18,1911)
    x,p,y,w,dev=load(folder,'dev')
    gate=dense(x,params,'gate')
    gate=np.exp(gate-gate.max(1,keepdims=True))
    gate/=gate.sum(1,keepdims=True)
    m=(gate*p).sum(1)
    b=learn(params,risk_inputs(x,p,m),m,y,w,'risk',40,23,1912)
    MODEL.mkdir(parents=True,exist_ok=True)
    DOC.mkdir(parents=True,exist_ok=True)
    np.savez(WEIGHTS,**params)
    info=dict(train=train,dev=dev,gate=n,risk=b,dev_mean_weights=gate.mean(0).tolist(),
              sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest())
    (DOC/'fit.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    fit(p.parse_args().folder)
