"""Report all competitors and paired uncertainty; all labels, including refusals, count."""
import json
import numpy as np
from src.evaluate09 import *
from src.predict09 import Forecast,mix
from training.select09 import NAMES,BLENDS,choices

def compare(g,actual,ix,model,models):
    n=len(g)
    histories=np.stack([g[:,j:j+20] for j in range(10)],1)
    pred,s=model(histories.reshape(-1,20,3))
    p={name:v.reshape(n,10,10) for name,v in pred.items()}
    s=s.reshape(n,10)
    slots={'first':np.zeros(n,int)}
    obs=np.linalg.norm(histories[:,:,-1],axis=2)
    slots['observed']=np.column_stack([obs[:,:9]<=.75*s[:,:9],np.ones(n,bool)]).argmax(1)
    for name,weights in BLENDS.items():
        y=mix(p,weights)
        margin=models[name]['margin'] if name in models else 0.
        slots[name]=choices(y,s,margin)
        if name in ('linear','frequency','tcn'):slots[name+'_rank']=choices(y,s,0.)
    # Only preceding, fully observed tasks are allowed to influence this adaptive experiment.
    experts=['gru','v08','tcn','linear_rank','observed']
    past=np.zeros(len(experts))
    selected=[]
    for i in range(n):
        if i and ix[i]-ix[i-1] not in (50,205):past.fill(0)
        selected.append(slots[experts[past.argmin()]][i])
        realized=actual[i,[slots[k][i] for k in experts]]
        past=.90*past+realized/max(.2,float(actual[i,:10].mean()))
    slots['adaptive']=np.array(selected)
    return slots

def compute(groups):
    names=groups[0]['slot']
    a=np.concatenate([r['y'][:,0] for r in groups]).astype(float)
    out={}
    gains={}
    for name in names:
        j=np.concatenate([r['slot'][name] for r in groups])
        v=np.concatenate([r['y'][np.arange(len(r['y'])),r['slot'][name]] for r in groups]).astype(float)
        delay=np.concatenate([r['t'][np.arange(len(r['t'])),19+r['slot'][name]]-r['t'][:,19] for r in groups])
        gains[name]=v
        matched=sum(np.dot(np.bincount(r['slot'][name],minlength=10),r['y'][:,:10].astype(float).mean(0)) for r in groups)/len(v)
        out[name]=dict(gain=mean_change(a,v),mean=float(v.mean()),wait=float(delay.mean()),p95_wait=float(np.percentile(delay,95)),
                   delay_matched_shuffle=100*(1-matched/a.mean()),worse=int(sum(v>a)),same=int(sum(v==a)),better=int(sum(v<a)))
    # Independent resampling of runs of 10 requests inside each 400-request segment.
    if all(len(r['y'])==400 for r in groups):
        rng=np.random.default_rng(31409)
        draws=rng.integers(40,size=(5000,len(groups),40))+40*np.arange(len(groups))[None,:,None]
        means={k:v.reshape(-1,10).mean(1)[draws].mean((1,2)) for k,v in gains.items()}
        for k in names:
            q=100*(1-means['gru']/means[k])
            out[k]['gru_relative']=mean_change(gains[k],gains['gru'])
            out[k]['interval']=np.percentile(q,[2.5,97.5]).tolist()
    return out

def main():
    model=Forecast(NAMES)
    models=json.loads((ROOT/'docs/select09.json').read_text())['models']
    groups=[]
    root=ROOT/'test-seti'
    results={}
    for key in list(COUNTS)+['later-'+k for k in UNSEEN]:
        ix,t,g,y,*_=segment(root,key[6:]) if key.startswith('later') else load(root,key)
        groups.append(dict(key=key,y=y,t=t,slot=compare(g,y,ix,model,models)))
        results[key]=compute(groups[-1:])
    for name,subset in [('legacy',groups[:10]),('additional',groups[5:10]),('unseen',groups[10:]),('all',groups)]:
        results[name]=compute(subset)
    rows=json.loads((ROOT/'run/results09/kararlar.json').read_text())['rows']
    j=np.concatenate([r['slot']['gru'] for r in groups])
    if not np.array_equal(j,[r['slot'] for r in rows]):raise ValueError('batch vs stream')
    summary={}
    candidate=Candidate()
    for name in PROFILES:
        study=[]
        for key in UNSEEN:study+=measure(candidate,key,segment(root,key),name)
        summary[name]=summarize(study)
    (ROOT/'docs/audit09.json').write_text(json.dumps(results,allow_nan=False,indent=2)+'\n')
    (ROOT/'docs/profiles09.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
    for k,x in results['unseen'].items():print(k,*[round(x[z],3) for z in ['gain','wait','gru_relative']],np.round(x['interval'],3))
if __name__=='__main__':main()
