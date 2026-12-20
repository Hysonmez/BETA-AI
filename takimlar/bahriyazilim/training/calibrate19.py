"""Lock operating point on the final calibration halves, no test-set loader."""
import json
import numpy as np
from src import wave17,stop16
from src.fusion19 import CONF,DOC,Uncertainty,load_weights,forecast,LIMIT
from .choose17 import validation,selected

def rows():
    a=wave17.Network()
    b=stop16.Network(stop16.Settings.load().seed)
    cfg=wave17.Settings.load()
    params=load_weights()
    for key,ix,g,y,t in validation('cal'):
        z=np.stack([a.infer(g[:,j:j+20]) for j in range(9)],1)
        j=selected(cfg,z)
        i=np.arange(len(j))
        picked=z[i,j]
        hist=g[i[:,None],j[:,None]+np.arange(20)]
        f=forecast(params,hist,np.stack((picked,b.infer(hist)),1))
        v=Uncertainty()
        c=wave17.Calibration(cfg)
        family=0 if key=='dev03' else 1 if key.startswith('dev') else 2
        for k,(m,r,e,*_) in enumerate(f):
            if k and ix[k]-ix[k-1]!=50:
                v=Uncertainty()
                c=wave17.Calibration(cfg)
            actual=y[k,j[k]]
            base=picked[k,0]
            scale=max(.025+.05*base,picked[k,21]-base)
            upper=base+c.margin_factor()*scale
            c.commit(base,scale,upper<=LIMIT)
            yield family,m,r,e,v.factor(),actual,upper,base
            v.observe(m,e,actual)
            c.observe(base,actual)

def counts(f,y,a):
    return [dict(n=int(sum(f==k)),good=int(sum((f==k)&a&(y<=LIMIT))),
                 bad=int(sum((f==k)&a&(y>LIMIT)))) for k in (0,1,2)]
def choose():
    d=np.array(list(rows()))
    f,m,r,e,q,y,upper,base=d.T
    ref=counts(f,y,upper<=LIMIT)
    trials=[]
    for s in (.85,.90,.95,1.,1.05,1.10,1.15,1.20,1.25,1.30):
        for risk in (.025,.05,.075,.1,.15,.20):
            a=(r<=risk)&(m+q*s*e<=LIMIT)
            score=counts(f,y,a)
            good=sum(t['good'] for t in score)
            bad=sum(t['bad'] for t in score)
            # False offers cost more, keep the same per-request risk budget as V17.
            ok=bad<=.015*len(m) and score[2]['bad']<=.015*score[2]['n']
            trials.append(dict(q=s,risk=risk,groups=score,ok=bool(ok),good=good,bad=bad))
    feasible=[t for t in trials if t['ok']]
    if not feasible: raise ValueError('no eligible operating point')
    # Penalize a wrong positive like ten missed calm windows. For ties prefer
    # lower risk, then the operating point closest to an unmodified scale.
    best=max(feasible,key=lambda t:(t['good']-10*t['bad'],-t['bad'],-abs(1-t['q']),-t['risk']))
    info=dict(reference=ref,best=best,trials=trials,mae=[float(np.abs(x-y).mean()) for x in (base,m)])
    (DOC/'calibration.json').write_text(json.dumps(info,indent=2)+'\n')
    CONF.write_text(json.dumps(dict(q=best['q'],risk=best['risk']),indent=2)+'\n')
    print(ref,best,info['mae'])
if __name__=='__main__':choose()
