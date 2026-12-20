import margin_ti16 as m
import numpy as np
import json
cpu,_=m.open_net('.','cpu',1)
ti,_=m.open_net('range4','tidl16',1,host=True)
parts=list(m.stream('prior'))
for _,ix,g,y,t in parts:
    m.check(ix,g,y,t)
summary={}
for mode in m.MODES:
    d,sig=m.replay(mode,parts,cpu,ti)
    if mode=='cpu':
        base=d['rows'][:,:2]
        first=sig
    if first!=sig:raise ValueError('different data')
    v=d['rows'][:,:2]
    summary[mode]=dict(n=len(v),sha=sig,steps=int(v[:,0].sum()+len(v)),cpu=int(d['trace'][:,:,4].sum()),
        matches=int((v==base).all(1).sum()),advice=int(v[:,1].sum()))
    print('VERIFIED',mode,summary[mode],flush=True)
open('smoke.json','w').write(json.dumps(summary,indent=2)+'\n')
