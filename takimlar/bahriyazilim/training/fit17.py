"""V1.7 joint predictor. Test data are not imported by the training loop."""
import hashlib, json, time, argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .fit15 import ROOT,TRAIN,DEV
from .fit16 import windows,predict
from .source17 import follow
from src.input17 import encode

DOC=ROOT/'docs/v17'
OUT=ROOT/'model/v17'
EPOCHS=22
SEEDS=(1711,1712,1713)
CONTROL=1700
BATCH=768

def data(part,include,device):
    parts=[]
    for i in (TRAIN if part=='fit' else DEV):
        g,y,ok=windows(i)
        parts.append((str(i),int(i>=6),g,y,ok))
    if include:
        for k,t,g,y in follow(part):
            ii=np.arange(19,len(g)-11)
            if part=='dev':ii=ii[ii+11<len(t)//2]
            assert (abs(np.diff(t)-.1)<.06).all()
            parts.append((k,2,g[ii[:,None]+np.arange(-19,1)],y[ii[:,None]+np.arange(2,12)],np.r_[np.ones(len(ii)-1,bool),False]))
    counts={k:len(g) for k,b,g,_,_ in parts}
    n=sum(counts.values())
    sizes=[sum(len(g) for _,q,g,_,_ in parts if b==q) for b in range(2+include)]
    g,y,ok=[np.concatenate(a) for a in zip(*(p[2:] for p in parts))]
    w=np.concatenate([np.full(len(g),n/len(sizes)/sizes[b],dtype='f') for k,b,g,_,_ in parts])
    x,s=encode(g)
    rel=np.log1p(y/s)
    lab=y<=1.5
    cost=np.log1p(y)+.20*(~lab)
    ranks=np.exp(-(cost-cost.min(1,keepdims=True))/.12)
    ranks/=ranks.sum(1,keepdims=True)
    send=lambda a:torch.as_tensor(np.ascontiguousarray(a,dtype='f'),device=device)
    return counts,tuple(map(send,[x,rel,lab,ranks,cost[:,:1]-cost[:,1:2]-.012,ok[:,None],w]))

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(24,64,batch_first=True)
        self.head=nn.Sequential(nn.Linear(88,96),nn.SiLU(),nn.Linear(96,42))
    def forward(self,x):
        h=self.gru(x)[0][:,-1,:]
        z=self.head(torch.cat((h,x[:,-1]),1))
        # 10 median forecasts, 10 safety logits, 10 ranking logits, 9 future
        # advantages and three ordered tail estimates at the first target.
        m=F.softplus(z[:,:10])
        a=m[:,:1]+F.softplus(z[:,39:40])
        b=a+F.softplus(z[:,40:41])
        c=b+F.softplus(z[:,41:42])
        return torch.cat([m,z[:,10:39],a,b,c],1)

@torch.no_grad()
def target(net,ds,step):
    x,y,l,r,c,ok,w=ds
    if step==0:return c.expand(-1,9)
    fut=predict(net,x)[:,30:38].clamp(0,2)
    return c+torch.cat((torch.zeros_like(c),torch.roll(fut,-1,0)),1)

def loss(z,y,l,r,adv,ok,w):
    err=(z[:,:10]-y).abs()
    order=-(r*F.log_softmax(z[:,20:30],1)).sum(1)
    bce=F.binary_cross_entropy_with_logits(z[:,10:20],l,reduction='none')
    qs=z.new_tensor([.75,.90,.975])
    d=y[:,:1]-z[:,39:42]
    tail=torch.maximum(d*qs,d*(qs-1)).mean(1)
    value=((z[:,30:39]-adv).square()*ok).mean(1)
    return ((err[:,0]+.45*err.mean(1)+.32*order+.38*bce[:,0]+.15*bce.mean(1)+1.55*tail+2.2*value)*w).mean()

def export(net,dev,seed):
    import onnx,onnxruntime as ort
    path=OUT/f'wave-{seed}.onnx'
    x=dev[0][::80].contiguous().cpu()
    net.cpu().eval()
    torch.onnx.export(net,x[:1],path,opset_version=13,input_names=['x'],output_names=['z'],
                      dynamic_axes={'x':{0:'batch'},'z':{0:'batch'}},dynamo=False)
    onnx.checker.check_model(str(path))
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    m=ort.InferenceSession(str(path),sess_options=opt,providers=['CPUExecutionProvider'])
    ref=predict(net,x).numpy()
    one=np.vstack([m.run(None,{'x':row[None]})[0] for row in x.numpy()])
    many=m.run(None,{'x':x.numpy()})[0]
    for a in (one,many):np.testing.assert_allclose(a,ref,rtol=1e-4,atol=1e-4)
    return dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size,inputs=len(x),
                max_abs=float(max(abs(one-ref).max(),abs(many-ref).max())))

def run(seed,fit,dev,device):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=Model().to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=.0028,weight_decay=.008)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,EPOCHS,eta_min=.00009)
    n,ds=fit
    m,dv=dev
    x,y,l,r,c,ok,w=ds
    best=float('inf')
    losses=[]
    started=time.monotonic()
    for e in range(EPOCHS):
        adv=target(model,ds,e)
        model.train()
        total=torch.zeros((),device=device)
        for b in torch.from_numpy(rng.permutation(len(x))).to(device).split(BATCH):
            optim.zero_grad(set_to_none=True)
            v=loss(model(x.index_select(0,b)),*(a.index_select(0,b) for a in (y,l,r,adv,ok,w)))
            v.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.5)
            optim.step()
            total+=len(b)*v.detach()
        sched.step()
        with torch.no_grad():
            z=predict(model,dv[0])
            metric=float(loss(z,*dv[1:4],target(model,dv,1),*dv[-2:]).item())
        if not np.isfinite(metric):raise RuntimeError('invalid training loss')
        losses.append(dict(epoch=e+1,fit=float((total/len(x)).item()),dev=metric))
        if metric<best and e>=7:
            best=metric
            state={k:v.cpu().clone() for k,v in model.state_dict().items()}
            chosen=e+1
        print(seed,e+1,round(metric,6),round(time.monotonic()-started,2),flush=True)
    model.load_state_dict(state)
    rec=dict(seed=seed,parameters=sum(a.numel() for a in model.parameters()),device=device,torch=str(torch.__version__),
             fit=n,dev=m,chosen=chosen,losses=losses,onnx=export(model,dv,seed))
    (DOC/f'fit-{seed}.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    print(seed,rec['onnx'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','mps'],default='cpu')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(3)
    DOC.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    for seeds,include in [(SEEDS,True),((CONTROL,),False)]:
        if a.resume and all((DOC/f'fit-{k}.json').exists() for k in seeds):continue
        fit=data('fit',include,a.device)
        dev=data('dev',include,a.device)
        print(fit[0],dev[0],flush=True)
        for seed in seeds:
            if a.resume and (DOC/f'fit-{seed}.json').exists():continue
            run(seed,fit,dev,a.device)
        del fit,dev
