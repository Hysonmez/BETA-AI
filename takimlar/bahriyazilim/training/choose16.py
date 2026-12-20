"""Lock one operating point using development and calibration voyages only."""
from pathlib import Path
from dataclasses import asdict,replace
import json,math
import numpy as np
from src.stop16 import ROOT,CONFIG,SEEDS,LIMIT,Network,Settings,advantage,local_scale

DOC=ROOT/'docs/v16'
BIASES=(-.025,-.0125,0.,.0125,.025)

def fitting(split):
    if split not in ('dev','cal'):raise ValueError('not a fitting split')
    for key in ('dev03','dev10','dev11'):
        with np.load(ROOT/'data/v15'/f'{split}-{key}.npz',allow_pickle=False) as z:
            yield key,z['ix'],z['g'][:,60:],z['y'],z['dt']

def cache(model,stream):
    for key,ix,g,y,t in stream:
        scores=np.stack([model.infer(g[:,j:j+20]) for j in range(10)],1)
        yield key,ix,scores,y,t

def picks(cfg,z):
    wait=np.stack([advantage(z[:,j],cfg.cap-j,cfg.mode)>cfg.wait_bias for j in range(cfg.cap)],1)
    return np.argmax(~np.c_[wait,np.zeros(len(z),bool)],1)

def utility(cfg,dev):
    groups=[[],[]]
    for key,ix,z,y,t in dev:
        slot=picks(cfg,z)
        a=np.arange(len(slot))
        v=y[a,slot]
        d=t[a,slot]
        groups[int(key!='dev03')].append(np.stack([v,y[:,0],d,(v<=LIMIT)&(d<=.9000001)],1))
    def score(group):
        v,first,delay,ok=np.concatenate(group).T
        return float(1-v.mean()/first.mean()+.30*ok.mean()-.06*delay.mean())
    return float(np.mean([score(g) for g in groups]))

def calibrate(cfg,cal):
    vals=[]
    for key,ix,z,y,t in cal:
        slot=picks(cfg,z)
        a=np.arange(len(slot))
        pred=z[a,slot]
        vals.extend((y[a,slot]-pred[:,0])/local_scale(pred))
    assert len(vals)==270
    return max(0.,float(sorted(vals)[math.ceil(.9*(len(vals)+1))-1]))

def train_only():
    trial={}
    for seed in SEEDS:
        info=json.loads((DOC/f'fit-{seed}.json').read_text())
        model=Network(seed)
        dev=list(cache(model,fitting('dev')))
        cal=list(cache(model,fitting('cal')))
        for mode in ['speed','rank','stop','blend']:
            cfg=Settings(seed,mode)
            grid=[(utility(replace(cfg,wait_bias=b),dev),b) for b in BIASES]
            bias=max(grid,key=lambda v:(v[0],-abs(v[1])))[1]
            cfg=replace(cfg,wait_bias=bias)
            cfg=replace(cfg,q=calibrate(cfg,cal))
            trial[f'{mode}-{seed}']=dict(settings=asdict(cfg),grid=grid,loss=info['dev_loss'])
    tag=min([f'blend-{k}' for k in SEEDS],key=lambda t:trial[t]['loss'])
    return dict(primary=tag,settings=trial[tag]['settings'],trials=trial)

if __name__=='__main__':
    cfg=train_only()
    print(cfg['primary'],cfg['settings'])
    CONFIG.write_text(json.dumps(cfg,indent=2,allow_nan=False)+'\n')
