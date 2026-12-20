"""Train matched-history experiments using only the locked fit and dev voyages."""
import argparse,copy,json,os,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from src.input15 import features
from .nets15 import build,NAMES
from .eval12 import inputs

ROOT=Path(__file__).resolve().parents[1]
SEED=1515
TRAIN=(0,1,2,6,7,8,9)
DEV=(3,10,11)
STEPS=(20,40,80)
EPOCHS=15
BATCH=512

def series(i):
    if i in (0,1,2,3):
        with np.load(ROOT/'data'/f'gyro{i}.npz',allow_pickle=False) as z:
            t,g,y,ok=(z[k] for k in ('t','gyro','speed','ok'))
    else:
        if i not in range(6,12):raise ValueError('unexpected fitting source')
        t,h=inputs(i)
        g=h[:,:15].reshape(-1,5,3).mean(1)
        y=np.sqrt(np.mean(h[:,21:].astype('d')**2,1))
        ok=np.ones(len(t),dtype=bool)
    return t,g.astype('f'),y,ok

def valid(t,ok):
    if not np.all(np.isfinite(t)): raise ValueError('time')
    delta=np.diff(t)
    bad=np.r_[0,np.cumsum(~ok)]
    gaps=np.r_[0,np.cumsum((delta<.04)|(delta>.16))]
    ix=np.arange(79,len(t)-11)
    return ix[(bad[ix+12]==bad[ix-79])&(gaps[ix+11]==gaps[ix-79])]

def subset(i):
    t,g,y,ok=series(i)
    ix=valid(t,ok)
    if i in DEV:
        ix=ix[ix+11<len(t)//2]
    if not len(ix):raise RuntimeError(('no windows',i))
    return g[ix[:,None]+np.arange(-79,1)],y[ix[:,None]+np.arange(2,12)].astype('f')

def split(ids):
    chunks=[subset(i) for i in ids]
    g,y=[np.concatenate(c) for c in zip(*chunks)]
    n=[len(x[0]) for x in chunks]
    boundary=sum(size for i,size in zip(ids,n) if i<4)
    w=np.where(np.arange(len(g))<boundary,len(g)/(2*boundary),len(g)/(2*(len(g)-boundary))).astype('f')
    assert np.isfinite(g).all() and np.isfinite(y).all() and min(n)>0
    return g,y,w,n

def prepared(data,w,name,device):
    G,y,weights,n=data
    family='gru' if name=='gru96' else 'cnn'
    xs,ss=zip(*(features(G[i:i+2048,-w:],family) for i in range(0,len(G),2048)))
    x=np.concatenate(xs)
    s=np.concatenate(ss)
    q=np.log1p(y/s)
    return [torch.from_numpy(np.ascontiguousarray(z,dtype=np.float32)).to(device) for z in (x,q,y<=1.5,weights)]

def lossfn(a,y,labels,w):
    mu=a[:,:10] if a.shape[1]==10 else a[:,:10]/4
    each=F.smooth_l1_loss(mu,y,beta=.18,reduction='none')
    if a.shape[1]==30:
        _,logit,q=a.chunk(3,dim=1)
        dq=y-q/4
        each=each+.32*F.binary_cross_entropy_with_logits(logit,labels,reduction='none')+.75*torch.maximum(.9*dq,-.1*dq)
    return ((each.mean(1)+each[:,0])*w).mean()

def train(name,w,tr,dv,device,dest):
    tag=f'{name}-{w//10}s'
    start=time.monotonic()
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    net=build(name,w).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002 if name=='gru96' else .001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS)
    x,y,label,wt=prepared(tr,w,name,device)
    vx,vy,vl,vw=prepared(dv,w,name,device)
    trace=[]
    best=float('inf')
    print('START',tag,x.shape,vx.shape,flush=True)
    for epoch in range(EPOCHS):
        net.train()
        perm=torch.from_numpy(rng.permutation(len(x))).to(device)
        accum=torch.zeros((),device=device)
        for b in perm.split(BATCH):
            opt.zero_grad(set_to_none=True)
            out=net(x.index_select(0,b))
            loss=lossfn(out,y.index_select(0,b),label.index_select(0,b),wt.index_select(0,b))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            accum+=loss.detach()*len(b)
        scheduler.step()
        net.eval()
        with torch.no_grad():
            z=torch.cat([net(b) for b in vx.split(BATCH)])
            l=(z[:,:10] if name=='gru96' else z[:,:10]/4).clamp(0,4)
            err=(l-vy).abs()
            score=float(((err.mean(1)+err[:,0])*vw).mean().item()/2)
            cost=float((accum/len(x)).item())
        if not np.isfinite([score,cost]).all():raise RuntimeError('nonfinite')
        if score<best:
            best=score
            i_best=epoch+1
            state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        trace.append(dict(epoch=epoch+1,train_loss=cost,validation_log_mae=score))
        print(tag,epoch+1,round(cost,6),round(score,6),round(time.monotonic()-start,2),flush=True)
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/(tag+'.npz'),**{k:v.numpy() for k,v in state.items()})
    meta=dict(name=name,seconds=w//10,parameters=NAMES[name],device=device,torch=str(torch.__version__),
        seed=SEED,batch=BATCH,train=dict(zip(map(str,TRAIN),tr[3])),dev_first_half=dict(zip(map(str,DEV),dv[3])),
        best_epoch=i_best,score=best,trace=trace,elapsed_s=time.monotonic()-start)
    (dest/(tag+'.json')).write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('SAVED',tag,i_best,best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['mps','cpu'],default='cpu')
    p.add_argument('--out',type=Path,default=ROOT/'run'/'fit15')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(6)
    tr,dv=split(TRAIN),split(DEV)
    print('FIT',tr[3],dv[3],flush=True)
    for w in STEPS:
        for name in NAMES:
            if a.resume and (a.out/f'{name}-{w//10}s.json').is_file():continue
            train(name,w,tr,dv,a.device,a.out)
            if a.device=='mps':torch.mps.empty_cache()
