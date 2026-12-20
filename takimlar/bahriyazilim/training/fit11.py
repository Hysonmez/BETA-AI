"""Train only on DMIAN 06–09. Equal weight per buffer. ONNX 1x1 layout for TI."""
import json
import numpy as np
import torch
from torch import nn
import onnx
from src.task import ROOT
from src.quality11 import transform,features,pack
from .buffers11 import windows

def dataset():
    obs=[]
    for i in range(6,10):
        for _,entry in windows(i,1.):
            if entry is not None:
                t,v,r,y=entry
                if (y>=0).all() and len(y)>=2:
                    obs.append((features(v,r), y))
    x,y=map(np.concatenate,zip(*obs))
    counts=np.array([len(q) for _,q in obs])
    scale=np.maximum(.0001,np.sqrt(np.mean(x**2,axis=0)))
    return transform(x,scale),scale,y,counts

def fit():
    torch.manual_seed(1100)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    x,scale,y,n=dataset()
    # A linear baseline uses exactly the same 48 inputs and the same training split.
    a=np.column_stack([x,np.ones(len(y))])
    log=np.log1p(y*10.)
    wt=np.repeat(1./n,n)
    coef=np.linalg.solve((a.T*wt)@a+np.eye(49), (a.T*wt)@log)
    np.savez(ROOT/'model/quality11.npz',scale=scale,linear=coef)
    net=nn.Sequential(nn.Linear(48,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,30)
    u=torch.from_numpy(x)
    v=torch.tensor(log,dtype=torch.float32)
    start=np.cumsum(n)-n
    right=np.concatenate([np.roll(np.arange(i,i+c),-1) for i,c in zip(start,n)])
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
    cnn=nn.Sequential(nn.Conv2d(48,64,1),nn.ReLU(),nn.Conv2d(64,32,1),nn.ReLU(),nn.Conv2d(32,4,1))
    with torch.no_grad():
        for l in (0,2,4):
            cnn[l].weight.zero_()
            cnn[l].bias.zero_()
            c=len(net[l].bias)
            cnn[l].weight[:c].copy_(net[l].weight[:,:,None,None]/(16 if l==0 else 1))
            cnn[l].bias[:c].copy_(net[l].bias)
        cnn[4].bias[1:]=torch.tensor([-.5,3.,0.])
        sample=torch.tensor(np.array([pack(x[i:i+c])[0] for i,c in zip(start,n)]))
        ref=net(u).flatten().numpy()
        check=cnn(sample)[:,0].flatten(1).numpy()
        np.testing.assert_allclose(np.concatenate([row[:c] for row,c in zip(check,n)]),ref,atol=2.e-6)
    path=str(ROOT/'model/quality11.onnx')
    torch.onnx.export(cnn.eval(),sample[:1],path,dynamo=False,opset_version=13,
                      input_names=['x'],output_names=['scores'])
    onnx.save(onnx.shape_inference.infer_shapes(onnx.load(path)),path)
    onnx.checker.check_model(path)
    ranks=[sample.numpy().max((1,2,3)),check.max(1),check.min(1),check.std(1)]
    idx=np.concatenate([r.argsort()[np.linspace(0,len(r)-1,24,dtype=int)] for r in ranks])
    (ROOT/'run').mkdir(exist_ok=True)
    np.save(ROOT/'run/cal11.npy',sample.numpy()[idx])
    info=dict(train=[6,7,8,9],windows=len(n),packets=len(y),seed=1100,epochs=30,
              learned_parameters=sum(a.numel() for a in net.parameters()),calibration=len(idx))
    (ROOT/'docs/fit11.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':
    fit()
