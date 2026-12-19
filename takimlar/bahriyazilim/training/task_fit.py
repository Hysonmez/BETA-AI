"""Fit and select only on voyages 00–03. Single batch of ten scores per decision."""
import json
from pathlib import Path
import numpy as np
from src.task import PAST,SLOTS,encode,ready,vector_forecast

def examples(i):
    with np.load(f'data/gyro{i}.npz') as z:
        g,t,ok,speed=[z[k] for k in ('gyro','t','ok','speed')]
    index=np.arange(PAST-1,len(g)-SLOTS-1)
    bad=np.r_[0,np.cumsum(~ok)]
    index=index[bad[index+SLOTS+2]==bad[index-PAST+1]]
    history=g[index[:,None]+np.arange(1-PAST,1)]
    target=index[:,None]+np.arange(2,SLOTS+2)
    x,scale=encode(history)
    return dict(history=history,x=x,scale=scale,idx=index,gyro=g[target],y=speed[target],
                current=np.linalg.norm(g[index],axis=1,keepdims=True),t=t)

def starts(d,phase=0):
    a=d['idx']
    start=np.flatnonzero((a-(PAST-1)-phase)%50==0)
    start=start[start+SLOTS<=len(a)]
    return start[a[start+SLOTS-1]==a[start]+SLOTS-1]

def choose(d,pred,start,policy):
    accepted=np.column_stack([ready(pred[start+j],d['scale'][start+j],j,policy)
                               for j in range(SLOTS)])
    return accepted.argmax(1)

def tune(d,pred):
    start=starts(d)
    choices=[(name,i/20) for name in ['absolute','relative'] for i in range(1,31)]
    if pred.shape[-1]>1:
        choices.extend(('rank',i/50) for i in range(11))
    def cost(rule):
        ix=choose(d,pred,start,rule)
        return float(d['y'][start,ix].mean())
    rule=min(choices,key=cost)
    return cost(rule),rule

def ridge(d,params):
    return vector_forecast(d['history'],params['w'])

def main():
    import torch
    from torch import nn
    torch.manual_seed(139)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    train=[examples(i) for i in range(3)]
    val=examples(3)
    def stack(k):return np.concatenate([d[k] for d in train])
    x,scale=stack('x'),stack('scale')
    y=stack('y')/scale
    # Pool axes to fit the same linear filter in every spatial direction.
    target=(stack('gyro')/scale[...,None]).transpose(0,2,1).reshape(-1,SLOTS)
    X=(stack('history')/scale[...,None]).transpose(0,2,1).reshape(-1,PAST).astype('d')
    cov=X.T@X
    cross=X.T@target
    best=float('inf')
    for l in [.1,10,100,1000,10000]:
        w=np.linalg.solve(cov+l*np.eye(len(cov)),cross).astype('f')
        p={'w':w}
        loss,rule=tune(val,ridge(val,p))
        if loss<best:
            best=loss
            params=dict(p,alpha=l,ridge_policy=rule)
    results={'current':tune(val,val['current']),'ridge':[best,params['ridge_policy']],
             'immediate':float(val['y'][starts(val),0].mean()),'epochs':[]}
    net=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,48),nn.ReLU(),
                      nn.Linear(48,SLOTS),nn.Softplus())
    optim=torch.optim.AdamW(net.parameters(),lr=.003)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,20)
    X,Y,V=map(torch.from_numpy,(x,y,val['x']))
    best=np.inf
    for epoch in range(20):
        net.train()
        for b in torch.randperm(len(X)).split(512):
            loss=nn.functional.smooth_l1_loss(net(X[b]),Y[b],beta=.4)
            optim.zero_grad()
            loss.backward()
            optim.step()
        scheduler.step()
        net.eval()
        with torch.no_grad():
            p=net(V).numpy()*val['scale']
        # Validation loss over all ten forecast horizons; tune the gate only after fitting.
        cost=float(np.mean(abs(p-val['y'])))
        results['epochs'].append(cost)
        if cost<best:
            best=cost
            state={k:v.detach().clone() for k,v in net.state_dict().items()}
            results['epoch']=epoch+1
    net.load_state_dict(state)
    with torch.no_grad():p=net(V).numpy()*val['scale']
    cost,rule=tune(val,p)
    results.update(net=(cost,rule),parameters=sum(v.numel() for v in net.parameters()))
    linear=ridge(val,params)
    blend,weight=min((tune(val,weight*p+(1-weight)*linear),weight)
                     for weight in (0.,.25,.5,.75,1.))
    results.update(blend=blend,weight=weight)
    np.savez('model/task.npz',weight=weight,blend_mode=blend[1][0],blend_threshold=blend[1][1],w=params['w'],alpha=params['alpha'],
             mode=rule[0],threshold=rule[1])
    torch.onnx.export(net,V[:1],'model/task.onnx',dynamo=False,opset_version=13,
                      input_names=['x'],output_names=['motion'],dynamic_axes={'x':{0:'batch'},'motion':{0:'batch'}})
    from src.task import TaskModel
    c=TaskModel()
    outputs=c.net.run(None,{'x':val['x']})[0]*val['scale']
    np.testing.assert_allclose(p,outputs,atol=2e-5,rtol=1e-5)
    Path('docs/task-val.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)

if __name__=='__main__':main()
