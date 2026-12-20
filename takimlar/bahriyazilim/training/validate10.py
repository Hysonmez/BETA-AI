"""Paired policy evaluation with identical GRU decisions and untouched new cuts."""
from src.task import ROOT
from src.evaluate10 import Candidate, measure, summarize
from src.evaluate09 import measure as previous
import numpy as np,json
def stats(rows):
    z=summarize(rows)
    z['good']=z['accepted']-z['wrong']
    z['risk']=z['wrong']/z['accepted'] if z['accepted'] else None
    z['approved_opportunities']=sum(r['first']>1.5>=r['measured'] and r['decision']=='oner' for r in rows)
    z['late']=sum(r['delay']>.9 for r in rows)
    return z

def pair(old,new):
    assert len(old)==len(new) and len(old)>0
    assert all((a['key'],a['ix'],a['slot'])==(b['key'],b['ix'],b['slot']) for a,b in zip(old,new))
    both=[(a,b) for a,b in zip(old,new) if a['decision']!=b['decision']]
    return dict(v09=stats(old),v10=stats(new),added=sum(b['decision']=='oner' for a,b in both),
            removed=sum(a['decision']=='oner' for a,b in both),
            added_bad=sum(b['decision']=='oner' and b['measured']>1.5 for a,b in both),
            removed_bad=sum(a['decision']=='oner' and a['measured']>1.5 for a,b in both))

def fresh():
    net=Candidate()
    old=[];new=[];result={}
    for src in json.loads((ROOT/'docs/sources10.json').read_text()):
        if 'error' in src: continue
        key=src['key']
        with np.load(ROOT/'data'/('blind10-'+key+'.npz'),allow_pickle=False) as z:
            d=[z[k] for k in ('ix','t','g','speed')]
        ix,t,g,y=d
        n=len(ix)
        if not (n==src['n'] and g.shape==(n,29,3) and t.shape==(n,29) and y.shape==(n,10)
            and np.all(np.diff(ix)>=50) and np.all(abs(np.diff(t)-.1)<.06)
            and np.all(y>=0) and all(np.isfinite(a).all() for a in d)):raise ValueError(key)
        a=previous(net,key,d)
        b=measure(net,key,d)
        result[key]=pair(a,b)
        old.extend(a);new.extend(b)
    result['combined']=pair(old,new)
    return result

if __name__=='__main__':
    out=ROOT/'run'
    out.mkdir(exist_ok=True)
    result=fresh()
    (out/'fresh10.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    for k,v in result.items():
        print(k,[(v[m]['n'],v[m]['good'],v[m]['wrong'],v[m]['missed'],v[m]['risk']) for m in ('v09','v10')])
