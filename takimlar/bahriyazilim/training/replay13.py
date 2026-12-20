"""Run the causal timing audit. Only a completed request updates the policy."""
import csv
import json
from pathlib import Path
import numpy as np
from src.replay13 import Shadow,BASE,GRID,METHODS,LIMIT,pick
from src.predict09 import Candidate
from src.task import ROOT
from .eval12 import inputs
from . import evaluate_compat13 as compat

SERIES=ROOT/'data/replay13'
CANOE=tuple(e['key'] for e in json.loads((ROOT/'docs/sources10.json').read_text()))
GROUPS={'canoe':CANOE,'prior':range(1,6),'dev':range(6,12),'seen':range(12,14)}

def series(key):
    if key in CANOE:
        with np.load(SERIES/f'canoe-{key}.npz',allow_pickle=False) as z:
            return tuple(z[k] for k in ('t','g','y','valid'))
    t,h=inputs(key)
    g=h[:,:15].astype(float).reshape(-1,5,3).mean(1).astype('f')
    y=np.sqrt(np.mean(h[:,21:].astype(float)**2,axis=1))
    return t,g,y,np.ones(len(t),bool)

def voyage(model,key,shift,seed):
    t,g,y,valid=series(key)
    app=Shadow(model,seed)
    rows=[]
    stats=[]
    excluded=0
    for index,o in enumerate(range(19+shift,len(t)-11,50),1):
        dt=np.diff(t[o-19:o+12])
        if not valid[o-19:o+12].all() or not ((dt>=.04)&(dt<=.16)).all():
            excluded+=1
            app.reset()
            continue
        app.begin()
        for j in range(10):
            app.step(g[o+j-19:o+j+1])
        # All methods have now committed. Only here do we inspect the targets.
        r=app.base
        a=o+2
        actual=y[a:a+10]
        delay=1000*(t[a:a+10]-t[a])
        ready=actual<=LIMIT
        chosen={m:app.choice.get(m,-1) for m in METHODS}
        s=r['slot']
        row=dict(voyage=key,id=index,origin=o,phase=shift//10,first=float(actual[0]),
                 best=float(min(actual)),opportunities=int(sum(ready)),strict=bool(np.any(ready&(delay<=900.0001))),
                 slot=s,estimate=r['estimate'],margin=r['margin'],upper=r['upper'],observed=float(actual[s]),
                 multiplier=float(GRID[app.foreign]),cold=float(GRID[app.factor]))
        for name,k in chosen.items():
            row[name+'_slot']=k
            row[name+'_value']=float(actual[k]) if k>=0 else None
            row[name+'_ms']=float(delay[k]) if k>=0 else None
        stats.append(app.close(actual))
        rows.append(row)
    return rows,stats,excluded

def summary(rows):
    n=len(rows)
    feasible=sum(r['opportunities']>0 for r in rows)
    ret=dict(n=n,possible=feasible,strict=sum(r['strict'] for r in rows),methods={})
    for name in METHODS:
        accept=[r for r in rows if r[name+'_slot']>=0]
        wrong=sum(r[name+'_value']>LIMIT for r in accept)
        late=sum(r[name+'_ms']>900.0001 for r in accept)
        # Retain original GRU diagnostic time when no approval was issued.
        total=sum(r[name+'_value'] if r[name+'_slot']>=0 else r['observed'] for r in rows)
        ret['methods'][name]=dict(approved=len(accept),wrong=wrong,correct=len(accept)-wrong,late=late,
                                  missed=feasible-len(accept)+wrong,
                                  gain=100*(1-total/sum(r['first'] for r in rows)))
    quota=min(m['approved'] for m in ret['methods'].values())
    ret['quota']=quota
    for m in ret['methods'].values():
        m['expected_wrong_at_quota']=quota*m['wrong']/m['approved'] if quota else None
    return ret

def assess(summary_by_key):
    failures={k:[] for k in METHODS[1:]}
    for name,log in failures.items():
        for key,trial in summary_by_key.items():
            if key.startswith('seen'):
                continue
            test=trial['methods'][name]
            ref=trial['methods']['gru']
            for field in ('wrong','late'):
                if test[field]>ref[field]:
                    log.append(key+' '+field)
            if key=='dev-0' and test['correct']<=ref['correct']:
                log.append('dev-0 no increase')
            if key=='canoe-0' and test['gain']<ref['gain']-.5:
                log.append('canoe-0 movement')
    return failures

def run(out,model=None):
    out.mkdir(parents=True,exist_ok=True)
    model=model or Candidate()
    stats={'canoe':[],'dmian':[]}
    results={}
    seeds={}
    start_grid={}
    # Seed selection uses only nominal motions from the other boat, never 12–13.
    for group in ('canoe','prior','dev'):
        for key in GROUPS[group]:
            _,scores,_=voyage(model,key,0,BASE)
            stats['canoe' if group=='canoe' else 'dmian'].extend(scores)
    for source,observations in stats.items():
        start_grid[source]=np.sum(observations,axis=0).tolist()
    for group in GROUPS:
        seeds[group]=pick(stats['dmian' if group=='canoe' else 'canoe'])
    for group,keys in GROUPS.items():
        for phase in range(5):
            label=f'{group}-{phase}'
            rows=[]
            excluded=0
            for key in keys:
                part,_,dropped=voyage(model,key,10*phase,seeds[group])
                rows.extend(part)
                excluded+=dropped
            if not phase:
                compat.check_nominal(rows,group,model)
                with (out/f'{group}.csv').open('w',newline='') as f:
                    wr=csv.DictWriter(f,fieldnames=rows[0].keys())
                    wr.writeheader()
                    wr.writerows(rows)
            results[label]=dict(**summary(rows),excluded=excluded,seed=float(GRID[seeds[group]]))
    data=dict(results=results,failures=assess(results),startup_counts=start_grid,grid=GRID.tolist())
    (out/'timing.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    print('timing',seeds,data['failures'])
    return data

if __name__=='__main__':
    run(ROOT/'run/replay13')
