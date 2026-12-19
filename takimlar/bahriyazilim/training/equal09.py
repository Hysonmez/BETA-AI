"""Post-hoc sensitivity check, deliberately giving simpler policies a hindsight advantage.
Use a randomized mixture of at most two fixed thresholds to match the mean GRU wait.
No resulting threshold is used in deployment or in the locked score.
"""
import json
import numpy as np
from src.evaluate09 import ROOT,UNSEEN,COUNTS,load,segment
from src.predict09 import Forecast

def evaluate(data,slots):
    _,t,g,y=data[:4]
    n=len(g)
    i=np.arange(n)
    target=np.mean(t[i,19+slots]-t[:,19])
    now=y[:,0].astype(float).mean()
    achieved=y[i,slots].astype(float).mean()
    result={'gru_wait':float(target),'gru_gain':float(100*(1-achieved/now))}
    def cost(j):
        return float((t[i,19+j]-t[:,19]).mean()),float(y[i,j].astype(float).mean())
    def scan(policy,grid):
        pairs=[(*cost(policy(m)),float(m)) for m in grid]
        combos=[]
        for w1,c1,m1 in pairs:
            for w2,c2,m2 in pairs:
                if w1<=target<=w2 and w1<w2:
                    ratio=float((target-w1)/(w2-w1))
                    combos.append((c1*(1-ratio)+c2*ratio,m1,m2,ratio))
        if not combos:raise ValueError('matched delay unavailable')
        c,m1,m2,ratio=min(combos)
        return dict(gain=float(100*(1-c/now)),relative=float(100*(1-achieved/c)),
                    thresholds=[m1,m2],second_probability=ratio)
    histories=np.stack([g[:,j:j+20] for j in range(9)],axis=1)
    pred,s=Forecast(['v08','frequency','linear'])(histories.reshape(-1,20,3))
    scale=s.reshape(n,9)
    def select(test):return np.column_stack([test,np.ones(n,bool)]).argmax(1)
    magnitude=np.linalg.norm(histories[:,:,-1],axis=2)
    result['observed']=scan(lambda m:select(magnitude<=scale*m),np.r_[-1,np.arange(0,2.01,.025),10])
    for k,z in pred.items():
        z=z.reshape(n,9,10)
        diff=np.column_stack([z[:,j,0]-z[:,j,1:10-j].min(1) for j in range(9)])
        result[k]=scan(lambda m:select(diff<=scale*m),np.r_[-100,np.arange(-.5,.501,.01),100])
    return result
def main():
    root=ROOT/'test-seti'
    keys=list(COUNTS)+['later-'+k for k in UNSEEN]
    clips=[load(root,k) if k in COUNTS else segment(root,k[6:]) for k in keys]
    slots=np.array([r['slot'] for r in json.loads((ROOT/'docs/card09/kararlar.json').read_text())['rows']])
    out={}
    for name,sub,indices in [('unseen',clips[10:],slots[1686:]),('legacy',clips[:10],slots[:1686])]:
        out[name]=evaluate([np.concatenate([z[i] for z in sub]) for i in range(4)],indices)
        print(name,out[name])
    (ROOT/'docs/equal09.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
