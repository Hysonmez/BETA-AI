"""Freeze two-sample model cutoffs before opening the last development slice."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from src.ready110 import ROOT,DOC,MODEL,GAP,approve


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    for line in (DOC/'lock.sha256').read_text().splitlines():
        digest,rel=line.split('  ',1)
        if sha(ROOT/rel)!=digest:
            raise ValueError(rel)


def pool(dm,follow,audit):
    from .fit_refine110 import segments
    for group,key,h in segments(dm,follow,'cal'):
        split=int(len(h)*.60)
        h=h[split:] if audit else h[:split]
        end=np.arange(208,len(h)-GAP-9,10)
        # x ends at e-1. e and e+1 remain unread. Target begins at e+2.
        x=h[end[:,None]+np.arange(-200,0)]
        y=h[end[:,None]+GAP+np.arange(10),:3]
        yield group,key,x,np.sqrt(np.square(y.astype('d')).sum(-1).mean(-1))


def counts(yes,y):
    grid=np.lib.stride_tricks.sliding_window_view(yes,9)
    i=np.flatnonzero(grid.any(1))
    hit=i+grid[i].argmax(1)
    unique=np.unique(hit)
    seen=np.lib.stride_tricks.sliding_window_view(y<=1.50,9).any(1)
    return dict(n=len(grid),opportunities=int(seen.sum()),yes=len(hit),wrong=int((y[hit]>1.50).sum()),
                distinct=len(unique),errors=int((y[unique]>1.50).sum()))


def stats(records,rule,foundation=None):
    out={}
    for group,key,z,y in records:
        flag=approve(*z.T,rule)|approve(*z.T,foundation)
        c=counts(flag,y)
        for part in ('all',group):
            q=out.setdefault(part,dict.fromkeys(c,0))
            for k,v in c.items():
                q[k]+=v
    return out


def choose(records,monitor=False,strict=None):
    total,per,minimal=(.05,.10,10) if monitor else (.01,.02,5)
    trials=[]
    for prob in [j/100 for j in range(50,100)]+[.995,.999]:
        for bound in [True,False]:
            rule=dict(p=prob,bound=bound)
            table=stats(records,rule,strict)
            ok=table['rough']['distinct']>=minimal
            for k,r in table.items():
                cap=total if k=='all' else per
                ok=ok and r['wrong']<=cap*r['yes'] and r['errors']<=cap*r['distinct']
            trials.append(dict(policy=rule,valid=ok,**table))
    def order(q):
        r,a=q['rough'],q['all']
        return r['distinct']-r['errors'],a['yes']-a['wrong'],-a['wrong'],q['policy']['p'],q['policy']['bound']
    good=[t for t in trials if t['valid']]
    win=max(good,key=order) if good else dict(policy=None,valid=False,**stats(records,None,strict))
    return dict(winner=win,eligible=len(good),trials=trials)


def prepare(dm,follow):
    cfg=ort.SessionOptions()
    cfg.inter_op_num_threads=cfg.intra_op_num_threads=1
    engine=ort.InferenceSession((MODEL/'ready.onnx').read_bytes(),cfg,providers=['CPUExecutionProvider'])
    records=[]
    for group,key,x,y in pool(dm,follow,False):
        z=np.vstack([engine.run(None,{'raw':row[None]})[0] for row in x]).astype('d')
        assert np.isfinite(z).all() and z[:,2].min()>=-1.e-6 and z[:,2].max()<=1.000001
        z[:,2]=np.clip(z[:,2],0,1)
        records.append((group,key,z,y))
    a=choose(records)
    offer=a['winner']['policy']
    b=choose(records,True,offer)
    watch=b['winner']['policy']
    out=dict(offer=a,watch=b)
    meta=dict(offer=offer,watch=watch,gap=GAP,sha256=sha(MODEL/'ready.onnx'))
    (MODEL/'policy.json').write_text(json.dumps(meta,indent=2)+'\n')
    (DOC/'calibration.json').write_text(json.dumps(out,indent=2)+'\n')
    names=[DOC/'plan.md',DOC/'calibration.json',DOC/'export.json',MODEL/'policy.json',MODEL/'ready.onnx',
           ROOT/'src/ready110.py',ROOT/'training/fit_ready110.py',ROOT/'training/cal_ready110.py',
           ROOT/'training/fit_refine110.py',ROOT/'training/fit_high17.py']
    (DOC/'lock.sha256').write_text(''.join(sha(f)+'  '+str(f.relative_to(ROOT))+'\n' for f in names))
    verify()
    for k,v in out.items():
        print(k,v['eligible'],v['winner'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dm',type=Path)
    p.add_argument('follow',type=Path)
    args=p.parse_args()
    prepare(args.dm,args.follow)
