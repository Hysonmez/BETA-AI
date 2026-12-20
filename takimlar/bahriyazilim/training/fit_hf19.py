"""Offline training. No access to any of the held-out evaluation sources."""
import argparse
from pathlib import Path
import json
import hashlib
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .fit_high17 import source
from src.hf19 import ROOT, DOC, MODEL, SEEDS, encode, accept, Predictor


def portions(dm, canoe, role):
    if role not in ('fit','dev','cal'):
        raise ValueError(role)
    for i in range(6,10):
        if role == 'dev':
            continue
        t, _ = source(dm, i, 1)
        split = t[int(len(t)*.8)]
        for sensor in ((1,2,3) if role=='fit' else (1,)):
            z, x = source(dm,i,sensor)
            valid = z < split if role=='fit' else z >= split
            yield 'rough', f'{i}-imu{sensor}', x[valid,:3]
    if role != 'fit':
        for i in (10,11):
            _, x = source(dm,i,1)
            first = x[:len(x)//2,:3]
            yield 'mild', str(i), np.array_split(first,2)[role=='cal']
    for entry in json.loads((ROOT/'docs/v17/sources.json').read_text()):
        if entry['part'] != ('fit' if role=='fit' else 'dev'):
            continue
        key = entry['key']
        raw = (canoe/f'later-{key}.raw').read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry['raw_sha'] or entry['gap_before'] < 10:
            raise ValueError('CANOE source')
        h = np.loadtxt(raw.splitlines()[1:-1],delimiter=',',usecols=range(4))
        if np.any(np.diff(h[:,0])<=0) or np.any(np.diff(h[:,0])>40000):
            raise ValueError('CANOE time')
        x = np.rad2deg(h[:entry['blocks']*10,1:]).astype('f')
        if role != 'fit':
            x = np.array_split(x,2)[role=='cal']
        yield 'canoe', key, x


def examples(dm,c,role):
    data, counts = [], {}
    for family,key,g in portions(dm,c,role):
        stops=np.arange(80,len(g)-19,6 if role=='fit' else 10)
        counts[key]=len(stops)
        for idx in np.array_split(stops, (len(stops)+2047)//2048):
            x,s = encode(g[idx[:,None]+np.arange(-80,0)])
            y = g[idx[:,None]+np.arange(20)]
            speed = np.sqrt((y[:,10:]**2).sum(2).mean(1))
            vel = y.reshape(-1,4,5,3).mean(2)/s[:,None,None]
            data.append((x,np.log1p(speed/s),speed,vel))
    return tuple(torch.from_numpy(np.concatenate(t,0)) for t in zip(*data)),counts


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(157,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),
                                nn.Linear(96,64),nn.SiLU(),nn.Linear(64,15))
    def forward(self,x):
        z=self.body(x)
        mu=F.softplus(z[:,:1])
        return torch.cat([mu,mu+F.softplus(z[:,1:2]),z[:,2:]],1)


def train_loss(z,y,speed,v):
    d=y-z[:,1]
    bce=F.binary_cross_entropy_with_logits(z[:,2],(speed<=1.5).float())
    return (F.smooth_l1_loss(z[:,0],y,beta=.075) + .95*torch.maximum(.90*d,-.10*d).mean()
        + .36*bce + .8*F.smooth_l1_loss(z[:,3:].reshape(-1,4,3),v,beta=.12))


def augment(x,y,speed,v):
    # Rotate about gravity and perturb amplitude while keeping normalized
    # vectors fixed. Interpretable as variation of angular-rate scale.
    angle = (torch.rand(len(x),1)-.5)*.8
    c,s = angle.cos(),angle.sin()
    for m in (x[:,:105].view(-1,35,3), v):
        a,b = m[:,:,0].clone(),m[:,:,1].clone()
        m[:,:,0]=a*c-b*s
        m[:,:,1]=b*c+a*s
    delta=(torch.rand(len(x))-.5)*1.1
    x[:,-1]+=delta
    return x,y,speed*delta.exp(),v


def fit(seed,fit_data,dev_data,counts):
    import onnx
    import onnxruntime as ort
    torch.manual_seed(seed)
    net=Net()
    n=32
    optim=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.005)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(optim,n,eta_min=.00009)
    start=time.monotonic()
    loss=[]
    for epoch in range(n):
        net.train()
        for ids in torch.randperm(len(fit_data[0])).split(768):
            args=augment(*(x.index_select(0,ids) for x in fit_data))
            optim.zero_grad(set_to_none=True)
            err=train_loss(net(args[0]),*args[1:])
            err.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.5)
            optim.step()
        lr.step()
        net.eval()
        with torch.no_grad():
            val=train_loss(net(dev_data[0]),*dev_data[1:]).item()
            if not loss or val < min(loss):
                state={k:q.clone() for k,q in net.state_dict().items()}
            loss.append(val)
        if epoch%5==0 or epoch==n-1:
            print(seed,epoch+1,round(val,5),round(time.monotonic()-start,1),flush=True)
    net.load_state_dict(state)
    probe=dev_data[0][::10].contiguous()
    file=MODEL/f'{seed}.onnx'
    torch.onnx.export(net,probe[:1],file,opset_version=13,dynamo=False,input_names=['x'],output_names=['z'],
                      dynamic_axes={'x':{0:'batch'},'z':{0:'batch'}})
    onnx.checker.check_model(str(file))
    op=ort.SessionOptions()
    op.intra_op_num_threads=op.inter_op_num_threads=1
    engine=ort.InferenceSession(str(file),op,providers=['CPUExecutionProvider'])
    with torch.no_grad():
        expected=net(probe).numpy()
    actual=engine.run(None,{'x':probe.numpy()})[0]
    single=np.vstack([engine.run(None,{'x':row[None]})[0] for row in probe.numpy()])
    for r in (actual,single):
        np.testing.assert_allclose(r,expected,atol=.0001,rtol=.0001)
    record=dict(seed=seed,parameters=sum(q.numel() for q in net.parameters()),samples=counts,
        fit=len(fit_data[0]),dev=len(dev_data[0]),epoch=int(np.argmin(loss))+1,loss=loss,
        export_max_abs=float(np.max(np.abs([actual-expected,single-expected]))),
        sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    (DOC/f'{seed}.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    return record['sha256']


def fit_all(dm,c):
    torch.set_num_threads(2)
    MODEL.mkdir(parents=True,exist_ok=True)
    DOC.mkdir(parents=True,exist_ok=True)
    tr,a=examples(dm,c,'fit')
    dv,b=examples(dm,c,'dev')
    shas={k:fit(k,tr,dv,dict(fit=a,dev=b)) for k in SEEDS}
    (MODEL/'policy.json').write_text(json.dumps(dict(sha256=shas,threshold=None),indent=2)+'\n')


def calibrate(dm,c):
    predictor=Predictor()
    history=[]
    for family,key,g in portions(dm,c,'cal'):
        j=np.arange(80,len(g)-19,10)
        # Each candidate forecast sees exactly its own 80-sample past.
        b=predictor.batch(g[j[:,None]+np.arange(-80,0)])
        y=np.sqrt(np.square(g[j[:,None]+np.arange(10,20)]).sum(2).mean(1))
        rows=np.arange(len(j)-8)[:,None]+np.arange(9)
        history.append((family,key,[(a[rows]) for a in (b['mu'],b['upper'],b['prob'],y)]))
    grid=[]
    for th in [None]+[k/100 for k in range(50,100)]:
        stats={name:dict(n=0,yes=0,wrong=0) for name in ('rough','mild','canoe','all')}
        for family,key,(mu,upper,prob,y) in history:
            call=accept(mu,upper,prob,th)
            hits=np.flatnonzero(call.any(1))
            vals=y[hits,call.argmax(1)[hits]]
            for name in (family,'all'):
                row=stats[name]
                row['n']+=len(y)
                row['yes']+=len(vals)
                row['wrong']+=int((vals>1.5).sum())
        a,r,k=(stats[s] for s in ('all','rough','canoe'))
        valid=(r['yes']>=5 and a['yes']>=30 and a['wrong']<=.03*a['yes'] and
               r['wrong']<=.05*r['yes'] and k['wrong']<=.05*k['yes'])
        grid.append(dict(threshold=th,valid=valid,**stats))
    qualified=[s for s in grid[1:] if s['valid']]
    chosen=max(qualified,key=lambda d:(d['all']['yes']-d['all']['wrong'],-d['all']['wrong'],d['threshold'])) if qualified else grid[0]
    policy=MODEL/'policy.json'
    settings=json.loads(policy.read_text())
    settings['threshold']=chosen['threshold']
    policy.write_text(json.dumps(settings,indent=2)+'\n')
    (DOC/'calibration.json').write_text(json.dumps(dict(choice=chosen,grid=grid),indent=2)+'\n')
    print('fixed',grid[0], 'selected',chosen,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dm',type=Path)
    p.add_argument('canoe',type=Path)
    p.add_argument('--only-calibrate',action='store_true')
    args=p.parse_args()
    if not args.only_calibrate:
        fit_all(args.dm,args.canoe)
    calibrate(args.dm,args.canoe)
