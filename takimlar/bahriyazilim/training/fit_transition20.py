"""Learn the distribution of an approaching calm interval from completed IMU rows.

All timestamps and split decisions are computed before constructing examples.
No input route for the fixed test trajectories. Each example has 200 past
rows, a 10-row gap and a 10-row reference. Only relative times are retained.
"""
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .fit_high17 import source
from src.refine110 import ROOT, session

def segments(dm, canoe, role, extra=None):
    if role not in ('fit','dev','cal'): raise ValueError('split')
    for i in range(6,10):
        t,_=source(dm,i,1)
        p,q=t[int(.70*len(t))],t[int(.80*len(t))]
        for sensor in ((1,2,3) if role=='fit' else (1,)):
            ts,x=source(dm,i,sensor)
            mask={'fit':ts<p,'dev':(ts>=p)&(ts<q),'cal':ts>=q}[role]
            yield f'dm{i}-{sensor}',ts[mask],x[mask]
    if role!='fit':
        for i in (10,11):
            ts,x=source(dm,i,1)
            m=len(ts)//4
            sl=slice(0,m) if role=='dev' else slice(m,2*m)
            yield 'mild'+str(i),ts[sl],x[sl]
    for row in json.loads((ROOT/'docs/v17/sources.json').read_text()):
        if row['part']!=('fit' if role=='fit' else 'dev'): continue
        key=row['key']
        raw=(canoe/f'later-{key}.raw').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=row['raw_sha'] or row['gap_before']<10:
            raise ValueError('CANOE source')
        a=np.loadtxt(raw.splitlines()[1:-1],delimiter=',',usecols=range(7))[:row['blocks']*10]
        if role!='fit': a=np.array_split(a,2)[role=='cal']
        yield 'canoe'+key,a[:,0]*1.e-6,np.c_[np.rad2deg(a[:,1:4]),a[:,4:]].astype('f')
    if extra and role=='fit':
        # Training inputs come only from the precommitted provenance manifest.
        manifest=json.loads((extra/'fit.json').read_text())
        for name,digest in sorted(manifest.items()):
            path=extra/name
            if json.loads((Path(__file__).resolve().parents[1]/'docs/v20/sources/train.json').read_text()).get(name)!=digest or Path(name).name!=name or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError('train-only source')
            with np.load(path,allow_pickle=False) as z:
                yield 'new-'+name,z['t_ns']*1.e-9,z['x'].astype('f')

def ends(ts,x):
    if x.shape!=(len(ts),6) or not np.isfinite(x).all() or not np.all(np.diff(ts)>0):
        raise ValueError('unknown units or shape')
    q=np.arange(200,len(x)-19)
    # Device timestamps can be batched. Check each closed block interval.
    w=ts[q[:,None]+np.arange(-191,20,10)]
    dt=np.diff(w,axis=1)
    return q[((dt>=.040)&(dt<=.160)).all(1)&(ts[q+10]-ts[q-1]>.020)]

def projection():
    eye=torch.eye(200)
    return torch.cat((eye.reshape(20,10,200).mean(1),
        eye[-60:].reshape(12,5,200).mean(1),eye[-20:].reshape(10,2,200).mean(1)))

def norm(x):
    return torch.sqrt(1.e-7+(x*x).sum(-1))

def vector(p):
    # Project histories on recent motion and acceleration. Retain the body
    # frame, invariant magnitudes and projections onto historical directions.
    g,a=p[:,:,:3],p[:,:,3:]
    a=a-a[:,10:20].mean(1,keepdim=True)
    scale=(.04+g[:,16:20].square().sum(2).mean(1,keepdim=True)).sqrt()
    acc=(.0025+a[:,14:20].square().sum(2).mean(1,keepdim=True)).sqrt()
    g=g/scale[:,:,None]
    a=a/acc[:,:,None]
    features=[]
    for v in (g,a):
        features.extend([v.flatten(1),norm(v)])
        for axis in (v[:,18:19],v[:,30:32].mean(1,keepdim=True)):
            features.append((v*axis).sum(2)/(.12+norm(axis)))
        features.append(norm(v[:,21:]-v[:,20:-1]))
    return torch.cat([*features,scale.log(),acc.log()],1).clamp(-6,6),scale

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp=nn.Sequential(nn.Linear(548,144),nn.SiLU(),nn.Dropout(.13),
            nn.Linear(144,80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,15))
    def forward(self,x):
        z=self.mlp(x)
        return z[:,0],.032+F.softplus(z[:,1]-2),z[:,2],z[:,3:]

def prepare(dm,c,role,extra,thin=False):
    data=[]; counts={}
    gen=np.random.default_rng(2042)
    for name,t,h in segments(dm,c,role,extra):
        q=ends(t,h)
        v=np.sqrt(np.convolve(np.square(h[:,:3].astype('d')).sum(1),np.ones(10)/10,'valid'))
        b=v[q[:,None]+np.arange(-200,0,10)]
        rough=np.median(b,axis=1)>=3
        calm=v[q+10]<=1.5
        # Sample on observed history only. Keep every near-crossing frame
        # in rough water. No resampling by future label or test performance.
        near=rough&(b[:,-1]<=5.5)
        keep=gen.random(len(q))<np.where(near,1.,np.where(rough,.095,.045))
        if thin and name.startswith('new-'):
            candidates=gen.permutation(np.flatnonzero(keep))
            pos=np.unique(q[candidates]//50,return_index=True)[1]
            keep[:]=False
            keep[candidates[pos]]=True
        counts[name]=dict(samples=len(h),valid=len(q),rough=int(rough.sum()),
             transitions=int((rough&calm).sum()),kept=int(keep.sum()),
             kept_transitions=int((rough&calm&keep).sum()),
             signal_hash=hashlib.sha256(h.astype('<f4').tobytes()).hexdigest())
        q=q[keep]
        for ix in np.array_split(q,len(q)//1000+1):
            if not len(ix):continue
            p=projection()@torch.from_numpy(h[ix[:,None]+np.arange(-200,0)])
            future=torch.from_numpy(h[ix[:,None]+np.arange(20),:3])
            y=(future[:,10:].square().sum(2).mean(1)).sqrt()
            v4=future.reshape(-1,4,5,3).mean(2)
            data.append((p,y,v4))
    return tuple(torch.cat(z) for z in zip(*data)),counts

def objective(net,p,y,v4,augment=False):
    if augment:
        angle=torch.randn(len(y),1)*.20
        c,s=angle.cos(),angle.sin()
        for a in [p[:,:,:3],p[:,:,3:],v4]:
            u,v=a[:,:,0].clone(),a[:,:,1].clone()
            a[:,:,0]=u*c-v*s
            a[:,:,1]=u*s+v*c
        # Preserve gravity. Amplitude jitter on angular velocity only.
        fac=torch.exp((torch.rand(len(y))-.5)*.80)
        p[:,:,:3]*=fac[:,None,None]
        v4*=fac[:,None,None]
        y=y*fac
    x,scale=vector(p)
    loc,w,logit,v=net(x)
    target=torch.log((y+.01)/scale[:,0])
    r=(target-loc)/w
    nll=w.log()+r+2*F.softplus(-r)
    cls=(y<=1.5).float()
    logit2=(.4121096508-scale[:,0].log()-loc)/w
    ce=F.binary_cross_entropy_with_logits(logit,cls)+F.binary_cross_entropy_with_logits(logit2,cls)
    trajectory=F.smooth_l1_loss(v,v4.flatten(1)/scale,beta=.12)
    return .4*nll.mean()+.5*ce+1.2*trajectory

class Export(nn.Module):
    def __init__(self,models):
        super().__init__()
        self.register_buffer('proj',projection())
        self.models=nn.ModuleList(models)
    def forward(self,raw):
        x,s=vector(self.proj@raw)
        preds=[]
        for net in self.models:
            loc,w,logit,_=net(x)
            p=.5*(logit.sigmoid()+((.4121096508-s[:,0].log()-loc)/w).sigmoid())
            mu=(loc.clamp(-6,5).exp()*s[:,0]-.01).clamp_min(0.)
            preds.append(torch.stack((mu,w,p),1))
        z=torch.stack(preds)
        return torch.cat((z.mean(0),torch.abs(z[0,:,2:3]-z[1,:,2:3])),1)

def fit(tr,dv,seed,epochs):
    torch.manual_seed(seed)
    net=Net()
    opt=torch.optim.AdamW(net.parameters(),lr=.0028,weight_decay=.02)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00009)
    history=[]
    for epoch in range(epochs):
        net.train()
        for ids in torch.randperm(len(tr[0])).split(768):
            opt.zero_grad(set_to_none=True)
            err=objective(net,*(a.index_select(0,ids) for a in tr),augment=True)
            err.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.5)
            opt.step()
        net.eval(); lr.step()
        with torch.no_grad(): dev=float(objective(net,*dv))
        if not history or dev<min(history):
            state={k:w.clone() for k,w in net.state_dict().items()}
        history.append(dev)
        if epoch%4==0: print(seed,epoch,dev,flush=True)
    net.load_state_dict(state)
    return net,dict(seed=seed,best_epoch=int(np.argmin(history))+1,dev_loss=history,
                    parameters=sum(w.numel() for w in net.parameters()))

def run(dm,c,out,extra=None,thin=False):
    import onnx
    start=time.monotonic()
    torch.set_num_threads(2)
    tr,train=prepare(dm,c,'fit',extra,thin)
    dv,dev=prepare(dm,c,'dev',None)
    print('train/dev',len(tr[0]),len(dv[0]),flush=True)
    out.mkdir(exist_ok=True,parents=True)
    models,history=zip(*(fit(tr,dv,s,24) for s in (2027,2051)))
    net=Export(models).eval()
    a=next(segments(dm,c,'dev'))[2]
    test=torch.from_numpy(np.stack([a[i:i+200] for i in range(0,len(a)-199,5)]))
    path=out/'transition.onnx'
    torch.onnx.export(net,test[:1],path,opset_version=13,dynamo=False,input_names=['raw'],
        output_names=['z'],dynamic_axes={'raw':{0:'n'},'z':{0:'n'}})
    onnx.checker.check_model(str(path))
    with torch.no_grad(): ref=net(test).numpy()
    eng=session(path.read_bytes())
    z=np.vstack([eng.run(None,{'raw':r[None]})[0] for r in test.numpy()])
    np.testing.assert_allclose(z,ref,atol=2.e-4,rtol=2.e-4)
    report=dict(fit=train,dev=dev,runs=history,export_test=len(z),
          max_abs=abs(z-ref).max(0).tolist(),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (out/'fit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('export',len(z),report['max_abs'],round(time.monotonic()-start,1))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('dm','canoe','out'):p.add_argument(name,type=Path)
    p.add_argument('--extra',type=Path)
    p.add_argument('--thin',action='store_true')
    a=p.parse_args()
    run(a.dm,a.canoe,a.out,a.extra,a.thin)
