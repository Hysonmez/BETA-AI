"""50 Hz window control study, train from separate DMIAN IMU1 trajectories."""
import json,time,hashlib,argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from src.fast16 import fast_input
from src.task import ROOT

DOC=ROOT/'docs/v16/fast'
WEIGHTS=ROOT/'model/v16'
SEEDS=(1611,1612)

def windows(folder,i):
    if i not in range(6,12):raise ValueError('fit sources only')
    f=folder/f'{i}-imu1.npy'
    h=json.loads((ROOT/f'docs/dm11-{i}.json').read_text())
    assert hashlib.sha256(f.read_bytes()).hexdigest()==next(v for k,v in h.items() if k.endswith('/imu1_data.npy'))
    x=np.load(f,allow_pickle=False)
    if i>=10:x=x[:len(x)//2]
    t=x[:,-1]
    a=np.rad2deg(x[:,3:6])
    idx=np.arange(0,len(x)-219,2)
    elapsed=t[idx+219]-t[idx]
    ix=idx[(elapsed>=2.09)&(elapsed<=2.29)]
    assert np.isfinite(a).all() and np.all(np.diff(t)>0)
    raw=a[ix[:,None]+np.arange(200)].reshape(-1,100,2,3).mean(2).astype('f')
    target=a[ix[:,None]+np.arange(210,220)]
    y=np.sqrt((target**2).sum(2).mean(1))[:,None].astype('f')
    return raw,y

def source(folder,indices):
    parts=[windows(folder,i) for i in indices]
    return tuple(np.concatenate(v) for v in zip(*parts))

class Fast(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(15,24,5,stride=2),nn.SiLU(),
            nn.Conv1d(24,32,5,stride=2),nn.SiLU(),
            nn.Conv1d(32,32,3,stride=2),nn.SiLU())
        self.end=nn.Sequential(nn.Linear(32*2+15,48),nn.SiLU(),nn.Linear(48,3))
    def forward(self,x):
        h=self.conv(x)
        v=self.end(torch.cat((h.mean(-1),h[:,:,-1],x[:,:,-1]),1))
        low=F.softplus(v[:,:1])
        return torch.cat((low,low+F.softplus(v[:,1:2]),v[:,2:3]),1)

def prepared(data,coarse,device):
    g,y=data
    items=[fast_input(g[b:b+1024],coarse) for b in range(0,len(g),1024)]
    x,s=(np.concatenate(a) for a in zip(*items))
    return [torch.as_tensor(np.ascontiguousarray(w,dtype='f'),device=device) for w in (x,np.log1p(y/s),y<=1.5)]

def loss(z,y,lab):
    diff=y-z[:,1:2]
    return (abs(y-z[:,:1])+.9*torch.maximum(.9*diff,-.1*diff)+
        .3*F.binary_cross_entropy_with_logits(z[:,2:],lab,reduction='none')).mean()

def train(seed,coarse,tr,dv,device):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    name=('coarse' if coarse else 'fast')+'-'+str(seed)
    net=Fast().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,18)
    x,t,l=tr
    a,b,c=dv
    log=[]
    start=time.monotonic()
    for epoch in range(18):
        net.train()
        for idx in torch.from_numpy(rng.permutation(len(x))).to(device).split(512):
            opt.zero_grad(set_to_none=True)
            cost=loss(net(x.index_select(0,idx)),t.index_select(0,idx),l.index_select(0,idx))
            cost.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            val=loss(torch.cat([net(q) for q in a.split(512)]),b,c).item()
            if not np.isfinite(val):raise RuntimeError('invalid loss')
            if not log or val<min(log):saved={k:v.cpu().clone() for k,v in net.state_dict().items()}
            log.append(float(val))
        print(name,epoch+1,round(val,6),round(time.monotonic()-start,1),flush=True)
    import onnx,onnxruntime as ort
    net.cpu().eval().load_state_dict(saved)
    test=a[::30].cpu().contiguous()
    dest=WEIGHTS/(name+'.onnx')
    torch.onnx.export(net,test[:1],dest,dynamo=False,opset_version=13,input_names=['x'],output_names=['out'],
                      dynamic_axes={'x':{0:'batch'},'out':{0:'batch'}})
    onnx.checker.check_model(str(dest))
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    run=ort.InferenceSession(str(dest),sess_options=opt,providers=['CPUExecutionProvider'])
    with torch.no_grad():ref=net(test).numpy()
    out=run.run(None,{'x':test.numpy()})[0]
    np.testing.assert_allclose(ref,out,rtol=1e-4,atol=1.e-4)
    rec=dict(name=name,train=len(x),dev=len(a),score=log,epoch=int(np.argmin(log))+1,
             parameters=sum(v.numel() for v in net.parameters()),max_abs=float(np.abs(ref-out).max()),
             sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),device=device,torch=str(torch.__version__))
    (DOC/(name+'.json')).write_text(json.dumps(rec,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--device',choices=('mps','cpu'),default='cpu')
    a=p.parse_args()
    torch.set_num_threads(3)
    data=source(a.source,range(6,10))
    val=source(a.source,(10,11))
    for coarse in (True,False):
        tr,dv=[prepared(q,coarse,a.device) for q in (data,val)]
        for seed in SEEDS:train(seed,coarse,tr,dv,a.device)
        del tr,dv
