"""Training only. Joint list ranking and fitted finite-horizon stopping values."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .fit15 import ROOT,TRAIN,DEV,series,valid
from src.input16 import encode

SEEDS=(1601,1602,1603)
EPOCHS=24
BATCH=512
OUT=ROOT/'model/v16'
DOC=ROOT/'docs/v16'

class Decision(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(16,40,batch_first=True)
        self.head=nn.Sequential(nn.Linear(56,64), nn.SiLU(), nn.Linear(64,31))
    def forward(self,x):
        z=self.gru(x)[0][:,-1,:]
        out=self.head(torch.cat([z,x[:,-1,:]],dim=1))
        # 10 log-speed estimates, 10 ranking logits, threshold logit, upper estimate,
        # 9 continuation advantages (remaining decisions 1 to 9).
        return torch.cat([F.softplus(out[:,:10]),out[:,10:21],F.softplus(out[:,21:22]),out[:,22:]],1)

def windows(i):
    if i not in TRAIN + DEV:
        raise ValueError("unapproved training source")
    t,g,y,ok=series(i)
    idx=valid(t,ok)
    if i in DEV:
        idx=idx[idx+11<len(t)//2]
    # The successor lookup stops at boat boundaries and gaps.
    succ=np.r_[np.diff(idx)==1,False]
    x=g[idx[:,None]+np.arange(-19,1)]
    labels=y[idx[:,None]+np.arange(2,12)]
    return x,labels,succ

def prep(ids,device):
    parts=[windows(i) for i in ids]
    sizes=[len(p[0]) for p in parts]
    g,y,succ=[np.concatenate(x,0) for x in zip(*parts)]
    n0=sum(v for i,v in zip(ids,sizes) if i<4)
    wt=np.where(np.arange(len(y))<n0,len(y)/(2*n0),len(y)/(2*(len(y)-n0)))
    x,s=encode(g)
    target=np.log1p(y/s)
    labels=y[:,:1]<=1.5
    # Costs are on a common absolute scale for adjacent histories.
    c=np.log1p(y)+.14*(y>1.5)
    logits=-(c-c.min(1,keepdims=True))/.145
    rank=np.exp(logits)
    rank/=rank.sum(1,keepdims=True)
    to=lambda a:torch.as_tensor(np.ascontiguousarray(a,dtype='f'),device=device)
    return tuple(map(to,[x,target,rank,labels,c[:,0:1]-c[:,1:2]-.016,succ[:,None],wt])),sizes

@torch.no_grad()
def predict(net,x):
    net.eval()
    return torch.cat([net(b) for b in x.split(1024)],0)

def targets(cost,net,x,epoch):
    # Back up the option to stop at the next instant using a *frozen* epoch.
    # Future samples are training labels only. The final successor is masked.
    if epoch==0:
        return cost.expand(-1,9)
    nxt=predict(net,x)[:,22:30].clamp(0,2)
    return cost+torch.cat((torch.zeros_like(cost),torch.roll(nxt,shifts=-1,dims=0)),dim=1)

def loss(out,target,rank,labels,adv,mask,wt):
    speed=F.smooth_l1_loss(out[:,:10],target,beta=.12,reduction='none')
    order=-(rank*F.log_softmax(out[:,10:20],1)).sum(1)
    event=F.binary_cross_entropy_with_logits(out[:,20:21],labels,reduction='none').squeeze(1)
    err=target[:,0]-out[:,21]
    q=torch.maximum(.9*err,-.1*err)
    continuation=(((out[:,22:]-adv)**2)*mask).mean(1)
    return ((speed[:,0]+.6*speed.mean(1)+.28*order+.2*event+.65*q+2.8*continuation)*wt).mean()

@torch.no_grad()
def dev(net,dv):
    x,t,r,l,c,ok,w=dv
    out=predict(net,x)
    error=abs(out[:,:10]-t)
    ce=-(r*F.log_softmax(out[:,10:20],1)).sum(1)
    event=(out[:,20].sigmoid()-l[:,0])**2
    # Stop-value validation against adjacent dev histories, no backpropagation.
    adv=targets(c,net,x,1)
    value=(((out[:,22:]-adv)**2)*ok).mean(1)
    return float(((.7*error[:,0]+.3*error.mean(1)+.14*ce+.3*event+2*value)*w).mean().item())

def export(net,x,seed):
    import onnx,onnxruntime as ort
    net=net.cpu().eval()
    X=x[::80].cpu().contiguous()
    dest=OUT/f'stop-{seed}.onnx'
    torch.onnx.export(net,X[:1],dest,opset_version=13,input_names=['x'],output_names=['decision'],
        dynamic_axes={'x':{0:'batch'},'decision':{0:'batch'}},dynamo=False)
    onnx.checker.check_model(str(dest))
    sess=ort.SessionOptions()
    sess.intra_op_num_threads=sess.inter_op_num_threads=1
    engine=ort.InferenceSession(str(dest),sess,providers=['CPUExecutionProvider'])
    ref=predict(net,X).numpy()
    single=np.vstack([engine.run(None,{'x':v[None]})[0] for v in X.numpy()])
    batch=engine.run(None,{'x':X.numpy()})[0]
    for a in (batch,single):
        np.testing.assert_allclose(a,ref,rtol=1e-4,atol=1e-4)
        assert np.unique(a,axis=0).shape[0]>1
    return dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),bytes=dest.stat().st_size,
                inputs=len(X),max_abs=float(max(abs(single-ref).max(),abs(batch-ref).max())))

def train(seed,train_data,validation,device):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    tr,nt=train_data
    dv,nv=validation
    x,t,r,l,c,ok,w=tr
    net=Decision().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.005)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=1.e-4)
    log=[]
    best=float('inf')
    start=time.monotonic()
    for epoch in range(EPOCHS):
        label=targets(c,net,x,epoch)
        net.train()
        total=torch.zeros((),device=device)
        order=torch.from_numpy(rng.permutation(len(x))).to(device)
        for b in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            out=net(x.index_select(0,b))
            cost=loss(out,*(v.index_select(0,b) for v in (t,r,l,label,ok,w)))
            cost.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.5)
            opt.step()
            total+=cost.detach()*len(b)
        schedule.step()
        value=dev(net,dv)
        if not np.isfinite(value):raise ValueError("non-finite dev loss")
        log.append(dict(epoch=epoch+1,loss=float((total/len(x)).item()),dev=value))
        if epoch>=9 and value<best:
            best=value
            state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            chosen=epoch+1
        print(seed,epoch+1,round(value,6),round(time.monotonic()-start,2),flush=True)
    net.load_state_dict(state)
    record=dict(seed=seed,parameters=sum(p.numel() for p in net.parameters()),device=device,
                torch=str(torch.__version__),train=dict(zip(map(str,TRAIN),nt)),dev=dict(zip(map(str,DEV),nv)),
                epochs=log,chosen=chosen,dev_loss=best,onnx=export(net,dv[0],seed))
    (DOC/f'fit-{seed}.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print('export',seed,record['onnx'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--device',choices=['mps','cpu'],default='cpu')
    a.add_argument('--resume',action='store_true')
    args=a.parse_args()
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True,parents=True)
    DOC.mkdir(exist_ok=True,parents=True)
    tr=prep(TRAIN,args.device)
    dv=prep(DEV,args.device)
    print('data',tr[1],dv[1],flush=True)
    for seed in SEEDS:
        if args.resume and (DOC/f'fit-{seed}.json').exists():continue
        train(seed,tr,dv,args.device)
