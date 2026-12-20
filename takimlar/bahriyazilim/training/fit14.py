"""Optional training only. Pohang 00–02 and DMIAN 06–09 for training, 03 and 10–11 for validation."""
import copy,json,time
from pathlib import Path
import torch
from torch import nn
import numpy as np
from src.model14 import ROOT,training_layout as encode,LIMIT
from .task_fit import examples
from .layout14 import convert,fold
from .eval12 import inputs

def batches(i):
    if i in (0,1,2,3):
        d=examples(i)
        return d['history'],d['y']
    if i not in range(6,12):
        raise ValueError('recording outside fit/development partition')
    t,h=inputs(i)
    g=h[:,:15].reshape(-1,5,3).mean(1)
    y=np.sqrt(np.mean(h[:,21:].astype('d')**2,1))
    j=np.arange(19,len(g)-11)
    return g[j[:,None]+np.arange(-19,1)],y[j[:,None]+np.arange(2,12)]

def data(ids):
    raw=[batches(i) for i in ids]
    g,v=map(np.concatenate,zip(*raw))
    x,s=encode(g)
    log=np.log1p(v/s)
    return (torch.tensor(x),torch.tensor(log,dtype=torch.float32),torch.tensor(v<=LIMIT,dtype=torch.float32),
            [len(a) for a,b in raw])

def network():
    return nn.Sequential(nn.Conv2d(8,24,(1,5),stride=(1,2)),nn.ReLU(),
                         nn.Conv2d(24,32,(1,3)),nn.ReLU(),
                         nn.Conv2d(32,32,(1,3)),nn.ReLU(),
                         nn.Conv2d(32,48,(4,4)),nn.ReLU(),nn.Conv2d(48,30,1))

def criterion(pred,y,label):
    mu,logit,q=pred.flatten(1).chunk(3,dim=1)
    reg=nn.functional.smooth_l1_loss(mu/4,y,beta=.18,reduction='none')
    cls=nn.functional.binary_cross_entropy_with_logits(logit,label,reduction='none')
    dq=y-q/4
    loss=reg+.32*cls+.75*torch.maximum(.9*dq,-.1*dq)
    return loss.mean()+loss[:,0].mean()

def train():
    start=time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(1414)
    torch.use_deterministic_algorithms(True)
    x,y,label,n=data((0,1,2,6,7,8,9))
    v,vy,vl,nv=data((3,10,11))
    net=network().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,15)
    trace=[]
    for e in range(15):
        net.train()
        # Equal sampling probability for the two acquisition domains.
        k=sum(n[:3])
        indices=torch.cat([torch.randperm(k),k+torch.randint(len(x)-k,(k,))])
        for j in indices[torch.randperm(len(indices))].split(512):
            opt.zero_grad()
            loss=criterion(net(x[j]),y[j],label[j])
            loss.backward()
            opt.step()
        lr.step()
        net.eval()
        with torch.no_grad():
            pred=torch.cat([net(b) for b in v.split(512)])
            score=float(criterion(pred,vy,vl))
            if not trace or score<min(trace):
                best=copy.deepcopy(net.state_dict())
            trace.append(score)
        print(e+1,score,round(time.monotonic()-start,1),flush=True)
    net.load_state_dict(best)
    net.eval()
    import onnx,onnxruntime as ort
    dst=ROOT/'model/wave14.onnx'
    torch.onnx.export(net,x[:1],dst,input_names=['x'],output_names=['raw'],opset_version=13,dynamo=False)
    onnx.save(convert(onnx.load(dst)),dst)
    onnx.checker.check_model(str(dst))
    session=ort.InferenceSession(str(dst),providers=['CPUExecutionProvider'])
    with torch.no_grad():
        for i in np.linspace(0,len(v)-1,64,dtype=int):
            test=session.run(None,{'x':fold(v[i:i+1].numpy())})[0]
            np.testing.assert_allclose(test,net(v[i:i+1]).numpy(),atol=1.e-4,rtol=1.e-4)
    rng=np.random.default_rng(1414)
    ix=np.r_[rng.choice(k,48,replace=False),rng.choice(np.arange(k,len(x)),48,replace=False)]
    np.save(ROOT/'run/cal14.npy',fold(x[rng.permutation(ix)].numpy()))
    np.save(ROOT/'run/probe14.npy',fold(v[np.linspace(0,len(v)-1,128,dtype=int)].numpy()))
    report=dict(seed=1414,train=n,dev=nv,params=sum(p.numel() for p in net.parameters()),best=np.argmin(trace).item()+1,
                loss=trace,seconds=time.monotonic()-start,torch=torch.__version__,numpy=np.__version__)
    (ROOT/'docs/v14/fit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=='__main__':
    train()
