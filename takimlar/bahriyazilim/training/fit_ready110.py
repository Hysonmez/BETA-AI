"""Development pool only. Eight new reads, two untouched before the target."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import onnxruntime as ort
from .fit_refine110 import segments,transform,Net,objective,augment
from src.ready110 import DOC,MODEL,GAP

SEEDS=(1111,1112,1113)


def bank():
    eye=np.eye(200,dtype='f')
    a=eye[:120].reshape(12,10,200).mean(1)
    b=eye[120:].reshape(16,5,200)
    slopes=b[:,3:].mean(1)-b[:,:2].mean(1)
    # Fully preserve final 50 ms. Ordered rows allow the MLP to evaluate slopes.
    return torch.tensor(np.vstack((a,b.mean(1),slopes,eye[-5:])))


def examples(dm,follow,part):
    items=[]
    counts={}
    for family,key,h in segments(dm,follow,part):
        end=np.arange(208,len(h)-GAP-9,5 if part=='fit' else 10)
        counts[key]=len(end)
        for q in np.array_split(end,(len(end)+2047)//2048):
            x=torch.matmul(bank(),torch.from_numpy(h[q[:,None]+np.arange(-200,0)]))
            # Four future velocity channels are auxiliary training targets only.
            future=torch.from_numpy(h[q[:,None]+np.arange(12),:3])
            speed=future[:,GAP:].square().sum(-1).mean(-1).sqrt()
            vel=future.reshape(-1,4,3,3).mean(2)
            items.append((x,speed,vel))
    return tuple(torch.cat(part) for part in zip(*items)),counts


def fit(seed,tr,dv,counts):
    torch.manual_seed(seed)
    net=Net()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02)
    epochs=26
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00008)
    hist=[]
    for epoch in range(epochs):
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
        if epoch%5==0:
            print(seed,epoch+1,round(val,6),flush=True)
    net.load_state_dict(state)
    meta=dict(seed=seed,params=sum(w.numel() for w in net.parameters()),counts=counts,
              fit=len(tr[0]),dev=len(dv[0]),loss=hist,epoch=int(np.argmin(hist)+1))
    (DOC/f'{seed}.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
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
        return (out[0]+out[1]+out[2])*(1./3.)


def train(dm,follow):
    import onnx
    torch.set_num_threads(2)
    DOC.mkdir(exist_ok=True,parents=True)
    MODEL.mkdir(exist_ok=True,parents=True)
    tr,t=examples(dm,follow,'fit')
    dv,d=examples(dm,follow,'dev')
    nets=[fit(seed,tr,dv,dict(fit=t,dev=d)) for seed in SEEDS]
    net=Release(nets).eval()
    data=next(segments(dm,follow,'dev'))[2]
    raw=torch.from_numpy(np.stack([data[i-200:i] for i in range(208,len(data)-11,10)]))
    path=MODEL/'ready.onnx'
    torch.onnx.export(net,raw[:1],path,opset_version=13,dynamo=False,input_names=['raw'],output_names=['z'],
        dynamic_axes={'raw':{0:'n'},'z':{0:'n'}})
    onnx.checker.check_model(str(path))
    opt=ort.SessionOptions()
    opt.inter_op_num_threads=opt.intra_op_num_threads=1
    engine=ort.InferenceSession(path.read_bytes(),opt,providers=['CPUExecutionProvider'])
    with torch.no_grad():
        ref=net(raw).numpy()
    z=np.vstack([engine.run(None,{'raw':h[None]})[0] for h in raw.numpy()])
    np.testing.assert_allclose(z,ref,atol=.0002,rtol=.0002)
    report=dict(n=len(z),abs_max=abs(z-ref).max(0).tolist(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                ir=onnx.load(path).ir_version,opset=13)
    (DOC/'export.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dm',type=Path)
    p.add_argument('follow',type=Path)
    a=p.parse_args()
    train(a.dm,a.follow)
