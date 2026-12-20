"""Heteroscedastic log-ratio forecasts. Uses exactly the fit_hf19 splits."""
import argparse
from pathlib import Path
import json
import hashlib
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .fit_hf19 import examples, augment
from src.hf19 import DOC, MODEL


class Ratio(nn.Module):
    def __init__(self):
        super().__init__()
        self.reg=nn.Sequential(nn.Linear(156,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),
            nn.Dropout(.12),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,14))

    def forward(self,x):
        a=self.reg(x[:,:-1])
        loc=a[:,:1]
        width=.025+F.softplus(a[:,1:2] - 2.)
        logit=(.4054651081081644-x[:,-1:]-loc)/width
        return torch.cat((F.softplus(loc),F.softplus(loc+2.19722457733622*width),logit,a[:,2:]),1)


def objective(z,y,speed,v):
    loc=torch.log(torch.expm1(z[:,0]).clamp_min(1.e-6))
    truth=torch.log(torch.expm1(y).clamp_min(1.e-6))
    scale=(torch.log(torch.expm1(z[:,1]).clamp_min(1.e-6))-loc).clamp_min(.01)/2.19722457733622
    pts=torch.linspace(-2,1.5,24)
    cdf=(pts[None]-loc[:,None])/scale[:,None]
    ce=F.binary_cross_entropy_with_logits(cdf,(truth[:,None]<=pts[None]).float())
    risk=F.binary_cross_entropy_with_logits(z[:,2],(speed<=1.5).float())
    q=truth-loc
    nll=(scale.log()+q/scale+2*F.softplus(-q/scale)).mean()
    dyn=F.smooth_l1_loss(z[:,3:].reshape(-1,4,3),v,beta=.09)
    return ce+.1*risk+.20*nll+.45*dyn


def fit(seed,tr,dv):
    import onnx,onnxruntime as ort
    torch.manual_seed(seed)
    net=Ratio()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.008)
    epochs=28
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00008)
    log=[]
    start=time.monotonic()
    for epoch in range(epochs):
        net.train()
        for ids in torch.randperm(len(tr[0])).split(768):
            x,y,s,v=augment(*(a.index_select(0,ids) for a in tr))
            opt.zero_grad(set_to_none=True)
            loss=objective(net(x),y,s,v)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.5)
            opt.step()
        lr.step()
        net.eval()
        with torch.no_grad():
            metric=objective(net(dv[0]),*dv[1:]).item()
            if not log or metric < min(log):
                state={k:q.clone() for k,q in net.state_dict().items()}
            log.append(metric)
        if epoch%4==0:
            print(seed,epoch+1,round(metric,5),round(time.monotonic()-start,1),flush=True)
    net.load_state_dict(state)
    probe=dv[0][::10].contiguous()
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
    rec=dict(seed=seed,parameters=sum(q.numel() for q in net.parameters()),
        fit=len(tr[0]),dev=len(dv[0]),epoch=int(np.argmin(log))+1,loss=log,
        export_max_abs=float(np.max(np.abs([actual-expected,single-expected]))),
        sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    (DOC/f'{seed}.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    return rec['sha256']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dm',type=Path)
    p.add_argument('canoe',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    tr=examples(args.dm,args.canoe,'fit')[0]
    dv=examples(args.dm,args.canoe,'dev')[0]
    settings=json.loads((MODEL/'policy.json').read_text())
    for seed in (1903,1904):
        settings['sha256'][str(seed)]=fit(seed,tr,dv)
    settings['threshold']=None
    (MODEL/'policy.json').write_text(json.dumps(settings,indent=2)+'\n')
