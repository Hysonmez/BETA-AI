"""Secondary checks on the same held-out scenarios. No parameter selection here."""
from pathlib import Path
import json
import numpy as np
from src.model14 import LIMIT,ROOT
from .eval14 import GROUPS
from .archive11 import evaluate

def diagnostics(groups):
    out={}
    for key,rows in groups.items():
        p={}
        for name in ('gru','simple','raw','adapt','hybrid'):
            matched=[r['methods'][name] for r in rows if r['methods'][name]['value']<=LIMIT]
            p[name]=dict(safe=len(matched),corrected_min=min((r['estimate'] for r in matched),default=None),
                         upper_min=min((r['upper'] for r in matched),default=None),
                         p_max=max((r['p'] for r in matched if r['p'] is not None),default=None))
        # Net contribution of the two complete policies, paired by identical requests.
        cases={}
        for r in rows:
            k=r['source'].removeprefix('suffix-')
            cases.setdefault(k,[]).append([r['first'],r['methods']['gru']['value'],r['methods']['hybrid']['value']])
        # Pool the old CANOE suffixes with the corresponding earlier trips.
        sums=np.array([np.sum(v,axis=0) for v in cases.values()])
        sample=np.random.default_rng(1414).integers(0,len(sums),(5000,len(sums)))
        first,gru,mix=sums[sample].sum(1).T
        diff=100*(gru-mix)/first
        p['paired']=dict(sources=len(sums),hybrid_better=int(sum(sums[:,1]>sums[:,2])),
                         exploratory_95_pp=np.percentile(diff,[2.5,97.5]).tolist())
        out[key]=p
    out['completed_only']=evaluate(range(1,6))['all']
    return out

def main():
    path=ROOT/'run/eval14'
    data=diagnostics({k:json.loads((path/(k+'.json')).read_text()) for k in GROUPS})
    (path/'diagnostics.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for k in GROUPS:
        print(k,data[k]['paired'])

if __name__=='__main__':
    main()
