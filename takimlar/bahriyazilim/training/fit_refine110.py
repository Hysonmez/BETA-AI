"""Fit a six-axis RMS distribution predictor. Only the development pool can be loaded."""
import argparse
from pathlib import Path
import hashlib,json,time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from src.refine110 import DOC,MODEL,ROOT,SEEDS,session
from .fit_high17 import source


def segments(dm,follow,part):
    if part not in ('fit','dev','cal'):
        raise ValueError('split')
    for i in range(6,10):
        t,_=source(dm,i,1)
        split=t[int(.70*len(t))]
        end=t[int(.75*len(t))]
        for s in ([1,2,3] if part=='fit' else [1]):
            ts,x=source(dm,i,s)
            keep={'fit':ts<split,'dev':(ts>=split)&(ts<end),'cal':ts>=end}[part]
            yield 'rough',f'{i}-{s}',x[keep]
    if part!='fit':
        for i in (10,11):
            t,x=source(dm,i,1)
            yield 'mild',str(i),np.array_split(x[:len(x)//2],2)[part=='cal']
    for row in json.loads((ROOT/'docs/v17/sources.json').read_text()):
        if row['part']!=('fit' if part=='fit' else 'dev'):
            continue
        key=row['key']
        raw=(follow/f'later-{key}.raw').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=row['raw_sha'] or row['gap_before']<10:
            raise ValueError('source')
        a=np.loadtxt(raw.splitlines()[1:-1],delimiter=',',usecols=range(7))
        if np.any(np.diff(a[:,0])<=0) or np.any(np.diff(a[:,0])>40000):
            raise ValueError('clock')
        h=np.c_[np.rad2deg(a[:,1:4]),a[:,4:]].astype('f')[:row['blocks']*10]
        if part!='fit':
            h=np.array_split(h,2)[part=='cal']
        yield 'canoe',key,h


def bank():
    # Linear projections. All rows end no later than the last input.
    # 12 x 100 ms remote, 16 x 50 ms recent, 16 local slopes and 5 x 20 ms.
    eye=np.eye(200,dtype='f')
    a=eye[:120].reshape(12,10,200).mean(1)
    b=eye[120:].reshape(16,5,200)
    slopes=b[:,3:].mean(1)-b[:,:2].mean(1)
    last=eye[-10:].reshape(5,2,200).mean(1)
    return torch.tensor(np.vstack((a,b.mean(1),slopes,last)))


def prepare(dm,follow,part):
    items=[]
    sizes={}
    for group,key,h in segments(dm,follow,part):
        end=np.arange(200,len(h)-19,6 if part=='fit' else 10)
        sizes[key]=len(end)
        for q in np.array_split(end,(len(end)+2047)//2048):
            a=torch.from_numpy(h[q[:,None]+np.arange(-200,0)])
            x=torch.matmul(bank(),a)
            truth=torch.from_numpy(h[q[:,None]+np.arange(20),:3])
            speed=(truth[:,10:].square().sum(-1).mean(-1)).sqrt()
            vel=truth.reshape(-1,4,5,3).mean(2)
            items.append((x,speed,vel))
    return tuple(torch.cat(c) for c in zip(*items)),sizes


def transform(p):
    v=p[:,:,:3]
    a=p[:,:,3:]
    # Only offset the mean projections, not the time differences.
    reference=a[:,12:28].mean(1,keepdim=True)
    acc=torch.cat((a[:,:28]-reference,a[:,28:44],a[:,44:]-reference),1)
    s=(.04+v[:,12:28].square().sum(2).mean(1)).sqrt()[:,None]
    t=(.0025+acc[:,12:28].square().sum(2).mean(1)).sqrt()[:,None]
    r=v/s[:,:,None]
    b=acc/t[:,:,None]
    dyn=torch.cat((r,b,r.square().sum(2,keepdim=True).sqrt(),b.square().sum(2,keepdim=True).sqrt()),2)
    return torch.cat((dyn.flatten(1),s.log(),t.log()),1).clamp(-6,6),s


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=nn.Sequential(nn.Linear(394,160),nn.SiLU(),nn.Dropout(.10),
            nn.Linear(160,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,15))

    def forward(self,x):
        y=self.core(x)
        width=.026+F.softplus(y[:,1:2]-2)
        return torch.cat((y[:,:1],width,y[:,2:]),1)


def objective(model,p,speed,vel):
    x,s=transform(p)
    z=model(x)
    loc,width=z[:,0],z[:,1]
    y=torch.log((speed+.01)/s[:,0])
    r=(y-loc)/width
    nll=(width.log()+r+2*F.softplus(-r)).mean()
    prob=(.4121096508-s[:,0].log()-loc)/width
    ce=F.binary_cross_entropy_with_logits(torch.cat([z[:,2],prob]),(speed<=1.5).float().repeat(2))
    target=vel/s[:,:,None]
    vec=F.smooth_l1_loss(z[:,3:].reshape(-1,4,3),target,beta=.10)
    d=y-loc-2.197224577*width
    pin=torch.maximum(.9*d,-.1*d).mean()
    return .25*nll+.36*ce+.70*vec+.5*pin


def augment(x,y,z):
    # Vary the planar mounting and the angular rate envelope.
    angle=(torch.rand(len(x),1)-.5)*.50
    c,s=angle.cos(),angle.sin()
    for u in (x[:,:,:3],x[:,:,3:],z):
        a,b=u[:,:,0].clone(),u[:,:,1].clone()
        u[:,:,0]=c*a-s*b
        u[:,:,1]=s*a+c*b
    scale=torch.exp((torch.rand(len(x))-.5)*1.15)
    return x*scale[:,None,None],y*scale,z*scale[:,None,None]


def fit(seed,tr,dv,counts):
    torch.manual_seed(seed)
    net=Net()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02)
    epochs=28
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00009)
    hist=[]
    start=time.monotonic()
    for e in range(epochs):
        net.train()
        for ids in torch.randperm(len(tr[0])).split(768):
            opt.zero_grad(set_to_none=True)
            err=objective(net,*augment(*(a.index_select(0,ids) for a in tr)))
            err.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.5)
            opt.step()
        net.eval()
        lr.step()
        with torch.no_grad():
            val=float(objective(net,*dv))
            if not hist or val<min(hist):
                state={k:v.clone() for k,v in net.state_dict().items()}
            hist.append(val)
        if e%4==0 or e==epochs-1:
            print(seed,e+1,round(val,5),round(time.monotonic()-start,1),flush=True)
    net.load_state_dict(state)
    rec=dict(seed=seed,params=sum(w.numel() for w in net.parameters()),counts=counts,
            fit=len(tr[0]),dev=len(dv[0]),loss=hist,epoch=int(np.argmin(hist))+1)
    (DOC/f'{seed}.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    return net


class Release(nn.Module):
    def __init__(self,nets):
        super().__init__()
        self.nets=nn.ModuleList(nets)
        self.register_buffer('bank',bank())

    def forward(self,raw):
        x,s=transform(torch.matmul(self.bank,raw))
        out=[]
        for net in self.nets:
            v=net(x)
            loc,width=v[:,0:1],v[:,1:2]
            p=.5*(v[:,2:3].sigmoid()+((.4121096508-s.log()-loc)/width).sigmoid())
            q=torch.cat((loc,loc+2.197224577*width),1)
            speed=(s*q.clamp(-6,5).exp()-.01).clamp_min(0.)
            out.append(torch.cat((speed,p),1))
        return (out[0]+out[1])*.5


def train(dm,follow):
    import onnx
    torch.set_num_threads(2)
    DOC.mkdir(exist_ok=True,parents=True)
    MODEL.mkdir(exist_ok=True,parents=True)
    tr,t=prepare(dm,follow,'fit')
    dv,d=prepare(dm,follow,'dev')
    nets=[fit(seed,tr,dv,dict(fit=t,dev=d)) for seed in SEEDS]
    net=Release(nets).eval()
    data=next(segments(dm,follow,'dev'))[2]
    raw=torch.from_numpy(np.stack([data[i:i+200] for i in range(0,len(data)-199,10)]))
    path=MODEL/'six.onnx'
    torch.onnx.export(net,raw[:1],path,opset_version=13,dynamo=False,input_names=['raw'],output_names=['z'],
        dynamic_axes={'raw':{0:'n'},'z':{0:'n'}})
    onnx.checker.check_model(str(path))
    engine=session(path.read_bytes())
    with torch.no_grad():
        ref=net(raw).numpy()
    z=np.vstack([engine.run(None,{'raw':h[None]})[0] for h in raw.numpy()])
    np.testing.assert_allclose(z,ref,atol=.0002,rtol=.0002)
    print('export',len(z),abs(z-ref).max(0))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dm',type=Path)
    p.add_argument('follow',type=Path)
    a=p.parse_args()
    train(a.dm,a.follow)
