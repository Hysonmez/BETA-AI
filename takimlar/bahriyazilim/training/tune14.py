"""Choose ranking coefficients on development voyages only, before any test."""
import json
import numpy as np
from src.model14 import Net,ROOT
from src.predict09 import Candidate
from src.policy14 import Policy
from .eval14 import datasets
from .task_fit import examples,starts

def development():
    d=examples(3)
    j=starts(d)
    yield 'Pohang-03',d['idx'][j],np.concatenate([d['history'][j],d['history'][j[:,None]+np.arange(1,10),-1]],1),d['y'][j]
    for k,ix,g,y,t in datasets('dev'):
        yield k,ix,g,y

def fit():
    net=Net()
    gru=Candidate()
    trials=[(w,z) for w in (.15,.30,.45,.60,.75,.9) for z in (.05,.15,.25) if w+z<=.951]
    rows=[dict(gru=w,trend=z,cnn=1.-w-z,voyages={}) for w,z in trials]
    for k,ix,g,y in development():
        apps=[Policy(net,gru,weights=(w,1.-w-z,z)) for w,z in trials]
        values=[[] for _ in apps]
        for i,index in enumerate(ix):
            if i and index!=ix[i-1]+50:
                for app in apps:
                    app.reset()
            active=set(range(len(apps)))
            for j in range(10):
                h=g[i,j:j+20]
                a,b=net.predict(h),gru.scores(h)[0]
                for l in list(active):
                    r=apps[l].step(h,j,a,b)
                    if r['state']=='selected':
                        v=float(y[i,j])
                        approved=r['decision']=='oner'
                        values[l].append([v,approved,approved and v>1.5])
                        apps[l].cal.observe(r['estimate'],v)
                        active.remove(l)
                if not active:
                    break
        for row,values_i in zip(rows,values):
            a,p,bad=np.array(values_i).T
            row['voyages'][k]=dict(n=len(ix),gain=float(100*(1-a.mean()/y[:,0].astype(float).mean())),approved=int(p.sum()),wrong=int(bad.sum()))
    for row in rows:
        v=list(row['voyages'].values())
        row['objective']=.5*v[0]['gain']+.25*(v[1]['gain']+v[2]['gain'])-100*sum(t['wrong'] for t in v)/sum(t['n'] for t in v)
    best=max(rows,key=lambda r:r['objective'])
    return dict(best=best,grid=rows)
if __name__=='__main__':
    obj=fit()
    (ROOT/'docs/v14/grid.json').write_text(json.dumps(obj,indent=2)+'\n')
    print(obj['best'])
