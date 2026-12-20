"""Paired comparisons of frozen methods. No training or selection of a new policy."""
from dataclasses import replace
from pathlib import Path
import argparse,csv,io,json
import numpy as np
from src.ensemble18 import agreement
from src.route18 import NAMES,Router,Policy
from .replay18 import DOC, GROUPS, cases, POHANG
from .shadow17 import stream as recent


def stats(x):
    ok=x[:,2]==1
    bad=x[:,6]>1.5
    late=x[:,7]>.9000001
    return dict(n=len(x),gain=round(100*(1-x[:,6].sum()/x[:,5].sum()),6),
                yes=int(ok.sum()),correct=int((ok&~bad&~late).sum()),wrong=int((ok&bad).sum()),
                late=int((ok&late).sum()),wait_ms=round(1000*x[:,7].mean(),3))


def choose(histories,cube,policy,po):
    app=Router(policy)
    indices=[]
    votes=[]
    for i,g in enumerate(histories):
        if i and not po and cube[i,0,0]-cube[i-1,0,0]!=50:
            app.reset()
        m=app.begin(g[:20])['model']
        indices.append(m)
        # No access to future decisions when applying the agreement guard.
        a=cube[i]
        visible=a[:,1]<=a[m,1]
        veto=agreement(m,np.where(visible,a[:,1],-1),visible&(a[:,2]==1))
        votes.append(False if veto else bool(a[m,2]))
        app.observe(a[:,6],a[:,7],a[:,2])
    chosen=cube[np.arange(len(histories)),indices].copy()
    chosen[:,2]=votes
    return chosen,indices


def compare(trace):
    rows=[]
    for group in GROUPS+('novel',):
        versions={name:[] for name in (*NAMES,'memory40','no_context','before_guard','v18')}
        for key,ix,g,y,t in cases(group):
            tag='.'+group+'.'+key
            cube=np.stack([trace[n+tag] for n in NAMES],axis=1)
            actual=trace['v18'+tag]
            reference,indices=choose(g,cube,Policy(),key in POHANG)
            np.testing.assert_array_equal(indices,actual[:,10])
            np.testing.assert_array_equal(reference[:,:9],actual[:,:9])
            static,_=choose(g,cube,replace(Policy(),use_context=False),key in POHANG)
            original=recent(cube,key in POHANG)
            for j,n in enumerate(NAMES):
                versions[n].append(cube[:,j])
            versions['memory40'].append(cube[np.arange(len(ix)),original])
            versions['no_context'].append(static)
            versions['before_guard'].append(cube[np.arange(len(ix)),indices])
            versions['v18'].append(actual[:,:10])
        for key,series in versions.items():
            rows.append(dict(group=group,model=key,**stats(np.concatenate(series))))
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def load(paths):
    z={}
    for f in paths:
        with np.load(f/'trace.npz',allow_pickle=False) as d:
            if set(z).intersection(d.files):
                raise ValueError('overlap')
            z.update({k:d[k] for k in d.files})
    return z


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folders',nargs='+',type=Path,default=[DOC/'board'])
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    text=compare(load(a.folders))
    if a.out:
        a.out.write_text(text)
    elif text!=(DOC/'comparisons.csv').read_text():
        raise ValueError('paired comparison changed')
    print('70 comparisons verified')
