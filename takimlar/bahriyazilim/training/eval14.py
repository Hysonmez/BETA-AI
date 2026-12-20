"""Run locked request-level replays. No choices may use an unseen label."""
import argparse
import json
from pathlib import Path
import numpy as np
from src.evaluate10 import COUNTS,POHANG,UNSEEN,load,segment,Planner,Candidate
from src.model14 import Net,ROOT,LIMIT
from src.policy14 import Policy

RESEARCH=('simple','raw','adapt','hybrid')
GROUPS=('prior','seen','legacy','fresh','mito')

def datasets(group):
    root=ROOT/'test-seti'
    if group=='legacy':
        for key in list(COUNTS)+['suffix-'+k for k in UNSEEN]:
            ix,t,g,y=(load(root,key) if key in COUNTS else segment(root,key[7:])[:4])
            yield key,ix,g,y[:,:10],t[:,19:29]-t[:,19:20]
    elif group=='mito':
        from .mito14 import LABELS
        for name in LABELS:
            with np.load(ROOT/'data/mito14'/f'{name}.npz',allow_pickle=False) as z:
                n=len(z['ix'])
                yield name,z['ix'],z['g'],z['speed'],np.broadcast_to(np.arange(10)*.1,(n,10))
    elif group=='fresh':
        for key in UNSEEN:
            with np.load(ROOT/'data/fresh14'/f'{key}.npz',allow_pickle=False) as z:
                yield key,z['ix'],z['g'],z['y'][:,21:],z['t'][:,21:]-z['t'][:,21:22]
    elif group in ('prior','seen','dev'):
        keys={'prior':range(1,6),'seen':(12,13),'dev':(10,11)}
        for i in keys[group]:
            with np.load(ROOT/'data'/f'motion11-{i}.npz',allow_pickle=False) as z:
                yield f'DMIAN-{i:02d}',z['ix'],z['g'],z['speed'],z['t']
    else:
        raise ValueError('unknown source')

def check(ix,g,y,t):
    n=len(ix)
    if (not n or g.shape!=(n,29,3) or y.shape!=(n,10) or t.shape!=y.shape or
        np.any(np.diff(ix)<50) or np.any(np.abs(t[:,0])>1e-6) or np.any(y<0)
        or np.any(abs(np.diff(t)-.1)>.061) or not all(np.isfinite(a).all() for a in (ix,g,y,t))):
        raise ValueError('bad or overlapping windows')

def commit(app,history,net,gru):
    chosen={}
    start={}
    for j in range(10):
        g=history[j:j+20]
        if 'gru' not in chosen:
            r=app['gru'].evaluate(g,j)
            if not j:
                start['gru']=r['estimate']
            if r['fallback']:
                raise RuntimeError('GRU unavailable')
            if r['state']=='selected':
                chosen['gru']=r
        pred=None
        for key in RESEARCH:
            if key in chosen:
                continue
            if key!='simple' and pred is None:
                pred=net.predict(g)
            r=app[key].step(g,j,pred)
            if not j:
                start[key]=r['corrected']
                if key=='raw':
                    start.update(p=float(pred[1,0]),q=float(pred[2,0]),last=float(np.linalg.norm(g[-1])))
            if r['state']=='selected':
                chosen[key]=r
        if len(chosen)==len(app):
            return chosen,start
    raise RuntimeError('unresolved request')

def replay(group,net,gru):
    rows=[]
    for key,ix,G,Y,T in datasets(group):
        check(ix,G,Y,T)
        app=dict(gru=Planner(gru),**{m:Policy(net,gru,m) for m in RESEARCH})
        for i,index in enumerate(ix):
            if i and key not in POHANG and index-ix[i-1]!=50:
                for model in app.values():
                    model.reset()
            chosen,start=commit(app,G[i],net,gru)
            # Inspect the target only after each policy has made its own final decision.
            y,t=Y[i],T[i]
            row=dict(initial=start,source=key,index=int(index),first=float(y[0]),best=float(y.min()),
                     feasible=bool(((y<=LIMIT)&(t<=.9000001)).any()),methods={})
            for name,r in chosen.items():
                j=r['slot']
                value=float(y[j])
                app[name].cal.observe(r['estimate'],value)
                row['methods'][name]=dict(j=j,value=value,delay=float(t[j]),approve=r['decision']=='oner',
                    upper=float(r['upper']),p=r.get('prob'),estimate=r.get('corrected',r['estimate']),scale=r.get('scale'))
            rows.append(row)
    return rows

def summarize(rows,method):
    first=np.array([r['first'] for r in rows])
    items=[r['methods'][method] for r in rows]
    def col(k):
        return np.array([r[k] for r in items])
    yes=col('approve')
    y=col('value')
    safe=y<=LIMIT
    late=col('delay')>.9000001
    return dict(n=len(items),gain=float(100*(1-y.mean()/first.mean())),first=float(first.mean()),
                chosen=float(y.mean()),safe=int(safe.sum()),approved=int(yes.sum()),wrong=int((yes&~safe).sum()),
                correct_ontime=int((yes&safe&~late).sum()),late=int(late.sum()),late_yes=int((late&yes).sum()),
                missed=int((~yes&safe).sum()),opportunities_missed=sum(bool(r['feasible']) and not bool(a) for r,a in zip(rows,yes&safe&~late)),
                delay_ms=float(1000*col('delay').mean()),mae=float(abs(y-col('estimate')).mean()),
                brier=float(((col('p')-safe)**2).mean()) if method not in ('simple','gru') else None,
                coverage=float((y<=col('upper')).mean()) if method!='simple' else None)

def table(rows):
    y=np.array([r['first'] for r in rows])
    preds={k:np.array([r['initial'][k] for r in rows]) for k in rows[0]['initial']}
    mae={k:float(np.abs(y-v).mean()) for k,v in preds.items() if k not in ('p','q','hybrid')}
    same_target=dict(mae=mae,brier=float(((preds['p']-(y<=LIMIT))**2).mean()),
                     q90_coverage=float((y<=preds['q']).mean()))
    return dict(n=len(rows),same_target=same_target,potential=sum(r['best']<=LIMIT for r in rows),
                feasible=sum(r['feasible'] for r in rows),methods={m:summarize(rows,m) for m in ('gru',)+RESEARCH})

def approve(report):
    checks={}
    for name in ('prior','seen','legacy','fresh'):
        g=report[name]['methods']['gru']
        h=report[name]['methods']['hybrid']
        for key in ('wrong','late_yes'):
            checks[name+'_'+key]=h[key]<=g[key]
        if name in ('legacy','fresh'):
            checks[name+'_gain']=h['gain']>=g['gain']-.5
    checks['prior_early']=report['prior']['methods']['hybrid']['correct_ontime']>0
    return dict(promote=all(checks.values()),checks=checks)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--groups',nargs='+',choices=GROUPS+('dev',),default=GROUPS)
    p.add_argument('--engine',choices=('cpu','tidl16','tidl8'),default='cpu')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    net=Net(a.engine)
    gru=Candidate()
    summary={}
    def save(name,data):
        (a.out/(name+'.json')).write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
    for name in a.groups:
        rows=replay(name,net,gru)
        s=table(rows)
        s['voyages']={k:table([r for r in rows if r['source']==k]) for k in sorted(set(r['source'] for r in rows))}
        summary[name]=s
        save(name,rows)
        print(name,s['n'],[(k,round(v['gain'],2),v['approved'],v['wrong'],v['late_yes']) for k,v in s['methods'].items()],flush=True)
    if set(a.groups)==set(GROUPS):
        summary['selection']=approve(summary)
    save('summary',summary)
if __name__=='__main__':
    main()
