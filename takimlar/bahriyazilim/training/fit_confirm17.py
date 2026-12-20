"""Training only. CPU PyTorch for the six-axis confirmation experiment."""
from pathlib import Path
from src.confirm17 import ROOT, GAPS, SEEDS, L, inputs
from .fetch11 import partition
import time, argparse, json, hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def load(path,i):
    f=path/f'{i}-imu1.npy'
    h=json.loads((ROOT/'docs'/f'dm11-{i}.json').read_text())
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h[f'{partition(i)}/trajectory_{i:02d}/imu1_data.npy']
    a=np.load(f,allow_pickle=False)
    assert a.shape[1]==7 and np.isfinite(a).all() and (np.diff(a[:,6])>0).all()
    return np.c_[np.rad2deg(a[:,3:6]),a[:,:3]],a[:,6]-a[0,6]

def material(path,i,section,mode):
    assert section in ('train','dev','cal')
    assert (i in range(6,10)) if section=='train' else (i in (10,11))
    h,t=load(path,i)
    if section!='train':
        z=(len(h)//20)*10
        h,t=(h[:z],t[:z]) if section=='dev' else (h[z:],t[z:])
    ends=np.arange(L,len(h)-max(GAPS)-9,4 if section=='train' else 10)
    batch=h[ends[:,None]+np.arange(-L,0)]
    x,s=inputs(batch,mode)
    truth=h[ends[:,None,None]+np.array(GAPS)[None,:,None]+np.arange(10),:3]
    y=np.sqrt((truth*truth).sum(3).mean(2))
    vel=truth.reshape(len(x),len(GAPS),2,5,3).mean(3).reshape(len(x),len(GAPS),6)
    return x,np.log1p(y/s).astype('f'),(y<=1.5).astype('f'),(vel/s[:,:,None]).astype('f')

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.front=nn.Sequential(nn.Conv1d(15,32,4,stride=2),nn.SiLU(),
            nn.Conv1d(32,48,5,stride=2),nn.SiLU(),nn.Conv1d(48,48,4,stride=2),nn.SiLU())
        self.head=nn.Sequential(nn.Linear(48*3+15,96),nn.SiLU(),nn.Linear(96,36))
    def forward(self,x):
        a=self.front(x)
        v=self.head(torch.cat([a.flatten(1),x[:,:,-1]],1)).reshape(-1,4,9)
        lo=F.softplus(v[:,:,:1])
        return torch.cat([lo,lo+F.softplus(v[:,:,1:2]),v[:,:,2:]],2)

def join(d,ids,section,mode):
    z=[material(d,i,section,mode) for i in ids]
    return tuple(torch.from_numpy(np.concatenate(x,axis=0)) for x in zip(*z))

def loss(z,t,p,vel):
    e=t-z[:,:,1]
    quant=torch.maximum(.9*e,-.1*e)
    smooth=F.smooth_l1_loss(z[:,:,0],t,reduction='none',beta=.1)
    bce=F.binary_cross_entropy_with_logits(z[:,:,2],p,reduction='none')
    vec=F.smooth_l1_loss(z[:,:,3:],vel,reduction='none',beta=.12).mean(-1)
    full=smooth+.85*quant+.22*bce+.5*vec
    return .5*(full.mean()+full[:,0].mean())

def augment(x,t,p,vel):
    theta=2*torch.pi*torch.rand(len(x),1)
    c,s=theta.cos(),theta.sin()
    u=x.clone()
    for k in (0,4,7,11):
        u[:,k]=c*x[:,k]-s*x[:,k+1]
        u[:,k+1]=s*x[:,k]+c*x[:,k+1]
    w=vel.clone()
    for k in (0,3):
        w[:,:,k]=c*vel[:,:,k]-s*vel[:,:,k+1]
        w[:,:,k+1]=s*vel[:,:,k]+c*vel[:,:,k+1]
    return u,t,p,w

def run(mode,seed,tr,dv,out):
    torch.manual_seed(seed)
    net=Net()
    epochs=22
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    started=time.monotonic()
    log=[]
    best=None
    for epoch in range(epochs):
        net.train()
        for ii in torch.randperm(len(tr[0])).split(512):
            opt.zero_grad(set_to_none=True)
            a,b,c,d=augment(*(q.index_select(0,ii) for q in tr))
            value=loss(net(a),b,c,d)
            value.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        net.eval()
        with torch.no_grad():
            z=net(dv[0])
            err=float(loss(z,*dv[1:]))
            if not log or err<min(log):best={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            log.append(err)
            if epoch%4==0 or epoch==epochs-1:print(mode,seed,epoch,round(err,5),round(time.monotonic()-started,1),flush=True)
        sched.step()
    net.load_state_dict(best)
    net.eval()
    import onnxruntime as ort
    f=out/f'{mode}-{seed}.onnx'
    torch.onnx.export(net,dv[0][:1],str(f),dynamo=False,opset_version=13,input_names=['x'],output_names=['z'],dynamic_axes={'x':{0:'n'},'z':{0:'n'}})
    options=ort.SessionOptions()
    options.inter_op_num_threads=options.intra_op_num_threads=1
    engine=ort.InferenceSession(str(f),sess_options=options,providers=['CPUExecutionProvider'])
    a=dv[0][::5]
    with torch.no_grad():z=net(a).numpy()
    raw=engine.run(None,{'x':a.numpy()})[0]
    np.testing.assert_allclose(raw,z,atol=2e-5,rtol=1e-4)
    meta=dict(mode=mode,seed=seed,parameters=sum(v.numel() for v in net.parameters()),training=len(tr[0]),dev=len(dv[0]),loss=log,epoch=int(np.argmin(log)+1),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),max_abs=float(np.max(abs(z-raw))))
    f.with_suffix('.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dm',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'run/fit-confirm17')
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    for mode in ('six','gyro'):
        tr=join(args.dm,range(6,10),'train',mode)
        dv=join(args.dm,[10,11],'dev',mode)
        for seed in SEEDS:run(mode,seed,tr,dv,args.out)
        del tr,dv
