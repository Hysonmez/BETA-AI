"""Pick one timing rule on the first 246 requests. Freeze before inspecting the new segments."""
import json,numpy as np
from src.predict09 import Forecast,ROOT,mix
from training.task_fit import examples,starts

NAMES=['v08','tcn','gru','frequency','linear']
BLENDS={k:{k:1.} for k in NAMES}
BLENDS.update(hybrid=dict(gru=.35,tcn=.35,linear=.2,frequency=.1),
              pair=dict(gru=.5,tcn=.5),residual=dict(v08=.5,gru=.25,tcn=.25),
              spectral=dict(v08=.7,frequency=.3))
def get():
    d=examples(3)
    ix=starts(d)
    g=d['history'][ix[:,None]+np.arange(10)]
    pred,s=Forecast(NAMES)(g.reshape(-1,20,3))
    return {k:v.reshape(len(g),10,10) for k,v in pred.items()},s.reshape(len(g),10),d['y'][ix]
def choices(p,s,margin):
    return np.column_stack([p[:,j,0]<=p[:,j,1:10-j].min(1)+s[:,j]*margin for j in range(9)]
                         +[np.ones(len(p),bool)]).argmax(1)
def main():
    pred,s,y=get()
    n=len(s)//2
    results={}
    for name,weights in BLENDS.items():
        p=mix(pred,weights)
        options=[]
        for m in ([0.] if name=='v08' else np.arange(-4,13)/100):
            j=choices(p[:n],s[:n],m)
            if j.mean()<=5:
                options.append((float(y[np.arange(n),j].mean()),float(j.mean()),float(m)))
        if options:
            cost,delay,margin=min(options)
            results[name]=dict(weights=weights,cost=cost,wait=delay*.1,margin=margin)
    best=min(results,key=lambda k:results[k]['cost'])
    cfg=dict(results[best],name=best,floor=.04,slope=.16)
    p=mix(pred,cfg['weights'])[n:]
    j=choices(p,s[n:],cfg['margin'])
    i=np.arange(len(j))
    mu=p[i,j,0]
    err=(y[n:][i,j]-mu)/(.04+.16*mu)
    cfg.update(quantile=max(0.,float(np.sort(err)[int(np.ceil(.9*(len(j)+1)))-1])),cal_n=len(j))
    for f,obj in [('model/choice09.json',cfg),('docs/select09.json',dict(n=n,models=results))]:
        (ROOT/f).write_text(json.dumps(obj,indent=2)+'\n')
    print(cfg)
if __name__=='__main__':main()
