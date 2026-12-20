"""Identical to the streaming ranking rule, with outcomes revealed only after each commitment."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
from .final08 import ROOT,COUNTS,POHANG,EARLY,FRESH,load
from .mission10 import Planner,PROFILES
from .predict09 import Candidate

UNSEEN=['20-16-07','21-11-31','20-18-07','21-14-08']
def segment(root,key):
    if key not in UNSEEN:raise ValueError('voyage')
    with np.load(root/'canoe'/f'suffix-{key}.npz',allow_pickle=False) as z:
        data=[z[k] for k in ('ix','t','g','speed','turn','path')]
    for a,shape in zip(data,[(400,),(400,29),(400,29,3),(400,14),(400,14,3),(400,14)]):
        if a.shape!=shape or not np.isfinite(a).all():raise ValueError('invalid input')
    ix,t,g,y,turn,path=data
    if (not np.issubdtype(ix.dtype,np.integer) or np.any(np.diff(ix)<50) or (ix<0).any() or
        np.max(abs(np.diff(t)-.1))>.06 or (y<0).any() or (path<0).any()
        or np.any(np.linalg.norm(turn,axis=2)>path+1e-5)):
        raise ValueError('invalid segments')
    return data

def choose(app,g):
    for slot in range(app.profile.cap+1):
        r=app.evaluate(g[slot:slot+20],slot)
        if r['fallback']:raise RuntimeError('benchmark refuses fallback')
        if r['state']=='selected':return r
    raise RuntimeError('deadline')

def measure(model,key,data,profile='standard'):
    app=Planner(model,profile)
    ix,t,G,Y,*extra=data
    b=app.profile.blocks
    if Y.shape[1]<b+app.profile.cap:raise ValueError('insufficient targets')
    rows=[]
    for i,index in enumerate(ix):
        if i and key not in POHANG and index!=ix[i-1]+50:app.reset()
        start=time.perf_counter_ns()
        r=choose(app,G[i])
        elapsed=(time.perf_counter_ns()-start)*1e-6
        slot=r['slot']
        outcome=lambda j:float(np.sqrt(np.mean(np.square(Y[i,j:j+b].astype(float)))))
        value=outcome(slot)
        row=dict(key=key,ix=int(index),ms=elapsed,delay=float(t[i,19+slot]-t[i,19]),
                 first=outcome(0),measured=value,**{k:v for k,v in r.items() if k not in ('forecast','state','fallback')})
        if extra:
            turn,path=extra
            for suffix,j in [('0',0),('1',slot)]:
                row['path'+suffix]=float(path[i,j:j+b].sum())
                row['net'+suffix]=float(np.linalg.norm(turn[i,j:j+b].sum(0)))
        rows.append(row)
        app.cal.observe(r['estimate'],value)
    return rows

def mean_change(a,b):
    if np.mean(a)<=0:raise ValueError('zero baseline')
    return float(100*(1-np.mean(b)/np.mean(a)))

def summarize(rows):
    def col(k):return np.array([r[k] for r in rows])
    a,b=col('first'),col('measured')
    accept=col('decision')=='oner'
    ok=b<=PROFILES[rows[0]['profile']].budget
    out=dict(n=len(rows),gain=mean_change(a,b),first=float(a.mean()),selected=float(b.mean()),
             wait=float(col('delay').mean()),accepted=int(accept.sum()),wrong=int(sum(accept&~ok)),
             missed=int(sum(~accept&ok)),coverage=float(np.mean(b<=col('upper'))),
             better=int(sum(b<a)),worse=int(sum(b>a)),same=int(sum(b==a)))
    for name in ['path','net']:
        if name+'0' in rows[0]:out[name]=mean_change(col(name+'0'),col(name+'1'))
    return out

def evaluate(root,out,model=None):
    model=model or Candidate()
    rows=[]
    for key in COUNTS:
        rows.extend(measure(model,key,load(root,key)))
    for key in UNSEEN:
        rows.extend(measure(model,'later-'+key,segment(root,key)))
    groups={'all':summarize(rows),'legacy':summarize(rows[:1686]),'unseen':summarize(rows[1686:])}
    for name,keys in [('Pohang',POHANG),('prior',EARLY),('additional',FRESH)]:
        groups[name]=summarize([r for r in rows if r['key'] in keys])
    times=[r['ms'] for r in rows]
    metric=dict(metrik_adi='ilk_firsata_gore_acisal_hiz_azalmasi_yuzde',metrik_degeri=groups['all']['gain'],
        ornek_sayisi=len(rows),gecikme_ort_ms=float(np.mean(times)),gecikme_p95_ms=float(np.percentile(times,95)),
        ek_metrikler=dict(mean_wait_s=groups['all']['wait'],unseen_gain=groups['unseen']['gain'],
                          legacy_gain=groups['legacy']['gain'],approved=groups["all"]["accepted"],wrong=groups["all"]["wrong"],missed=groups["all"]["missed"],coverage=groups['all']['coverage']))
    out.mkdir(exist_ok=True,parents=True)
    for name,obj in [('kararlar',dict(model=model.cfg,motor=model.motor,groups=groups,rows=rows)),('sonuc',metric)]:
        (out/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
    return metric
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path(os.getenv('CIKTI_DIZINI',ROOT/'run/results10')))
    a=parser.parse_args()
    print(evaluate(Path(os.getenv('TEST_SETI',ROOT/'test-seti')),a.out))
