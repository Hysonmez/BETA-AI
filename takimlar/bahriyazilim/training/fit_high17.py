"""DMIAN 06-09 only, separate chronological validation including 10-11."""
from pathlib import Path
import numpy as np
import hashlib,json,time,argparse
import torch
from torch import nn
from torch.nn import functional as F
from src.high17 import ROOT,WEIGHTS,DOC,SEEDS,transform
from .fit16 import predict
from .fetch11 import partition

def source(folder,i,sensor):
    if not 6<=i<=11 or sensor not in (1,2,3):raise ValueError('source')
    f=folder/f'{i}-imu{sensor}.npy'
    meta=json.loads((ROOT/f'docs/dm11-{i}.json').read_text())
    if hashlib.sha256(f.read_bytes()).hexdigest()!=meta[f'{partition(i)}/trajectory_{i:02d}/imu{sensor}_data.npy']:raise ValueError('source')
    arr=np.load(f,allow_pickle=False)
    if not np.all(np.diff(arr[:,6])>0) or not np.isfinite(arr).all():raise ValueError('time')
    return arr[:,6],np.c_[np.rad2deg(arr[:,3:6]),arr[:,:3]].astype('f')

def subset(folder,i,dev):
    t,g=source(folder,i,1)
    cutoff=t[int((.8 if i<10 else .5)*len(t))]
    if i>=10 and not dev:raise ValueError('leak')
    for s in ([1] if dev else [1,2,3]):
        t,g=source(folder,i,s)
        keep=t>=cutoff if dev and i<10 else t<cutoff
        yield g[keep]

def prepare(folder,dev,device):
    rows=[]
    for i in range(6,12 if dev else 10):
        for arr in subset(folder,i,dev):
            end=np.arange(80,len(arr)-19,5 if dev else 4)
            for b in range(0,len(end),2048):
                q=end[b:b+2048]
                x=arr[q[:,None]+np.arange(-80,0)]
                y=arr[q[:,None]+np.arange(20),:3]
                z,s=transform(x)
                speed=np.sqrt((y[:,10:]**2).sum(-1).mean(1))
                vel=y.reshape(-1,4,5,3).mean(2).reshape(-1,12)/s
                rows.append((z,np.log1p(speed/s[:,0]),speed<=1.5,vel))
    return tuple(torch.as_tensor(np.concatenate(a),device=device,dtype=torch.float32) for a in zip(*rows))

class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(28,64,batch_first=True)
        self.end=nn.Sequential(nn.Linear(92,96),nn.SiLU(),nn.Linear(96,15))
    def forward(self,x):
        z=self.end(torch.cat((self.gru(x)[0][:,-1],x[:,-1]),1))
        a=F.softplus(z[:,:1])
        return torch.cat((a,a+F.softplus(z[:,1:2]),z[:,2:]),1)

def loss(z,y,l,v):
    d=y-z[:,1]
    return (F.smooth_l1_loss(z[:,0].contiguous(),y.contiguous(),beta=.10)+.7*torch.maximum(.9*d,-.1*d).mean()
        +.32*F.binary_cross_entropy_with_logits(z[:,2],l)+.85*F.smooth_l1_loss(z[:,3:].contiguous(),v.contiguous(),beta=.10))

def fit(seed,train,val,device):
    torch.manual_seed(seed)
    gen=np.random.default_rng(seed)
    model=Forecaster().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,18)
    hist=[]
    start=time.monotonic()
    for e in range(18):
        model.train()
        for b in torch.from_numpy(gen.permutation(len(train[0]))).to(device).split(768):
            opt.zero_grad(set_to_none=True)
            x,y,l,v=[a.index_select(0,b) for a in train]
            err=loss(model(x),y,l,v)
            err.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.5)
            opt.step()
        sched.step()
        with torch.no_grad():metric=loss(predict(model,val[0]),*val[1:]).item()
        if not hist or metric<min(hist):state={k:q.cpu().clone() for k,q in model.state_dict().items()}
        hist.append(metric)
        print(seed,e+1,round(metric,5),round(time.monotonic()-start,2),flush=True)
    model.cpu().eval().load_state_dict(state)
    import onnx,onnxruntime as ort
    path=WEIGHTS/f'high-{seed}.onnx'
    check=val[0][::40].contiguous().cpu()
    torch.onnx.export(model,check[:1],path,opset_version=13,dynamo=False,input_names=['x'],output_names=['z'],
      dynamic_axes={'x':{0:'batch'},'z':{0:'batch'}})
    onnx.checker.check_model(str(path))
    ref=predict(model,check).numpy()
    run=ort.InferenceSession(str(path),providers=['CPUExecutionProvider'])
    actual=run.run(None,{'x':check.numpy()})[0]
    np.testing.assert_allclose(actual,ref,atol=1e-4,rtol=1e-4)
    meta=dict(seed=seed,fit=len(train[0]),dev=len(val[0]),epoch=int(np.argmin(hist))+1,loss=hist,
      params=sum(v.numel() for v in model.parameters()),max_abs=float(np.max(abs(actual-ref))),
      sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (DOC/f'{seed}.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--device',choices=['cpu','mps'],default='cpu')
    a=p.parse_args()
    DOC.mkdir(exist_ok=True,parents=True)
    WEIGHTS.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(3)
    tr=prepare(a.folder,False,a.device)
    dv=prepare(a.folder,True,a.device)
    for seed in SEEDS:fit(seed,tr,dv,a.device)
