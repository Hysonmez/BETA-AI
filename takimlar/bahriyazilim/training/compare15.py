"""Paired replay and predeclared gates. Test data never enters calibration."""
import argparse,csv,json,math,hashlib,time
from pathlib import Path
import numpy as np
from src.predict15 import Predictor,band,take,upper,LIMIT,TAGS,BASE,RECAL,SIMPLE,MODES,ROOT
from .eval14 import GROUPS

DATA=ROOT/'data/v15'
REPORT=ROOT/'docs/v15'
ALL=('dev','cal')+GROUPS
TIME=.9000001

def read():
    data={}
    for meta in json.loads((DATA/'index.json').read_text()):
        group,key=meta['group'],meta['key']
        with np.load(DATA/f'{group}-{key}.npz',allow_pickle=False) as z:
            ix,g,y,dt=(z[k] for k in ('ix','g','y','dt'))
        assert len(ix)==meta['n'] and g.shape==(len(ix),89,3) and np.all(np.diff(ix)>=50)
        assert y.shape==dt.shape==(len(ix),10) and np.all(y>=0) and np.all(np.isfinite(y))
        assert np.all(np.diff(dt)>.03999) and np.all(np.diff(dt)<.16001) and np.all(dt[:,0]==0)
        assert np.all(np.isfinite(g))
        data[group,key]=(ix,g,y,dt)
    return data

def choose(net,g):
    """Batch over separate requests, never over future steps of the same request."""
    n=len(g)
    active=np.arange(n)
    slots=np.full(n,-1,int)
    mu=np.empty(n,dtype=float)
    first=np.empty(n,dtype=float)
    for j in range(10):
        if not len(active):break
        history=g[active,80-net.width+j:80+j]
        pred=np.concatenate([net.forecast(history[b:b+192]) for b in range(0,len(history),192)])
        if j==0:first[:]=pred[:,0]
        select=take(pred,j)
        done=active[select]
        slots[done]=j
        mu[done]=pred[select,0]
        active=active[~select]
    if np.any(slots<0):raise RuntimeError('unselected')
    return slots,mu,first

def quantile(rows):
    if not rows:raise ValueError('empty calibration')
    errors=np.array([(v-mu)/(.04+.16*mu) for v,mu in rows])
    rank=min(len(rows),math.ceil(.9*(len(rows)+1)))
    return max(0.,float(np.sort(errors)[rank-1]))

def replay(tag,data):
    net=Predictor(tag)
    cal=[]
    for (group,key),(_,g,y,_) in data.items():
        if group!='cal':continue
        slots,mus,_=choose(net,g)
        cal.extend(zip(y[np.arange(len(y)),slots],mus))
    q=quantile(cal) if tag!=BASE else json.loads((ROOT/'model/choice09.json').read_text())['quantile']
    rows=[]
    for (group,key),(ix,g,y,dt) in data.items():
        if group=='cal':continue
        slots,mus,initial=choose(net,g)
        state=band(q)
        for i,(origin,j,mu) in enumerate(zip(ix,slots,mus)):
            if i and key not in ('04','05') and origin-ix[i-1]!=50:state=band(q)
            bound=upper(state,g[i,:80+j],mu)
            advised=bool(bound<=LIMIT)
            # Reveal realized values only after committing. The next request is >= 50 blocks away.
            value=float(y[i,j])
            delay=float(dt[i,j])
            state.observe(mu,value)
            rows.append(dict(group=group,source=key,ix=int(origin),step=int(j),mu=float(mu),upper=float(bound),
                advised=advised,value=value,delay_ms=delay*1000,first=float(y[i,0]),first_hat=float(initial[i]),
                ok=bool(value<=LIMIT),late=bool(delay>TIME),
                possible=bool(((y[i]<=LIMIT)&(dt[i]<=TIME)).any())))
    return dict(tag=tag,quantile=q,n_cal=len(cal) if tag!=BASE else 246,rows=rows)

def summarize(rows):
    def col(key):return np.asarray([v[key] for v in rows])
    y,first=col('value'),col('first')
    yes,ok,late=col('advised'),col('ok'),col('late')
    valid=ok&~late&yes
    return dict(n=len(y),gain=float(100*(1-y.mean()/first.mean())),wait_ms=float(col('delay_ms').mean()),
        possible=int(col('possible').sum()),chosen_ok=int(ok.sum()),approved=int(yes.sum()),wrong=int((yes&~ok).sum()),
        late_yes=int((yes&late).sum()),both=int((yes&~ok&late).sum()),correct_ontime=int(valid.sum()),
        missed=int(col('possible').sum()-valid.sum()),coverage=float((y<=col('upper')).mean()),
        first_mae=float(np.abs(first-col('first_hat')).mean()),chosen_mae=float(np.abs(y-col('mu')).mean()))

def report(results):
    return {g:summarize([r for r in results['rows'] if r['group']==g]) for g in ('dev',)+GROUPS}

def gates(candidate,base):
    issues=[]
    for group in GROUPS:
        c,b=candidate[group],base[group]
        for k in ('wrong','late_yes'):
            if c[k]>b[k]:issues.append(group+'_'+k)
        if group in ('legacy','fresh') and c['gain']<b['gain']-.5:issues.append(group+'_gain')
    if candidate['prior']['correct_ontime']<1:issues.append('prior_early')
    if sum(candidate[g]['correct_ontime']-base[g]['correct_ontime'] for g in GROUPS)<0:issues.append('fewer_ontime')
    return issues

def writecsv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def combine(results,out):
    stats={tag:report(results[tag]) for tag in MODES}
    identity=lambda d:[(r['group'],r['source'],r['ix'],r['first'],r['possible']) for r in d['rows']]
    ids=identity(results[BASE])
    assert len(ids)==len(set(ids)) and all(identity(d)==ids for d in results.values())
    fail={tag:gates(stats[tag],stats[BASE]) for tag in TAGS}
    dev_scores={tag:json.loads((REPORT/f'{tag}.json').read_text())['score'] for tag in TAGS}
    summary=dict(preselected=min(dev_scores,key=dev_scores.get),dev_scores=dev_scores,failures=fail,
        quantiles={m:results[m]['quantile'] for m in MODES},metrics=stats)
    out.mkdir(exist_ok=True,parents=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    writecsv(out/'groups.csv',[dict(tag=tag,group=g,**v) for tag in MODES for g,v in stats[tag].items()])
    trips=[]
    for m in MODES:
        for g,k in sorted(set((r['group'],r['source']) for r in results[m]['rows'])):
            trips.append(dict(tag=m,group=g,source=k,**summarize([r for r in results[m]['rows'] if (r['group'],r['source'])==(g,k)])))
    writecsv(out/'trips.csv',trips)
    writecsv(out/'decisions.csv',[dict(tag=m,**r) for m in MODES for r in results[m]['rows']])
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'run/compare15')
    p.add_argument('--ready',action='store_true',help='Cache completed candidates during fitting')
    p.add_argument('--cache',type=Path,default=ROOT/'run/pred15')
    a=p.parse_args()
    a.cache.mkdir(parents=True,exist_ok=True)
    data=read()
    results={}
    for tag in MODES:
        if a.ready and tag in TAGS and not (REPORT/(tag+'.json')).is_file():continue
        f=a.cache/f'{tag}.json'
        if not a.ready or not f.exists():
            start=time.monotonic()
            record=replay(tag,data)
            f.write_text(json.dumps(record,separators=(',',':'),allow_nan=False))
            print(tag,'complete',len(record['rows']),round(time.monotonic()-start,1),flush=True)
        results[tag]=json.loads(f.read_text())
    if len(results)==len(MODES):
        summary=combine(results,a.out)
        print('selected on development',summary['preselected'])
if __name__=='__main__':main()
