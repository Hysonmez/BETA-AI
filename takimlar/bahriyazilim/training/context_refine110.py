"""Optional secondary operating point, locked on the same calibration set."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from src.refine110 import MODEL,DOC,ROOT,accept
from .cal_refine110 import prepare
from .fit_refine110 import segments


def calibrate(dm,follow):
    scores=prepare(dm,follow)
    policy=json.loads((MODEL/'policy.json').read_text())
    masks={}
    for family,key,h in segments(dm,follow,'cal'):
        ends=np.arange(200,len(h)-19,10)
        g=h[ends[:,None]+np.arange(-200,0),:3].reshape(-1,20,10,3).mean(2).astype('d')
        masks[key]=np.square(g).sum((1,2))/20>2.25
    rows=[]
    for cutoff in np.arange(50,100)/100:
        for upper in (True,False):
            totals={k:dict(yes=0,wrong=0,distinct=0,errors=0) for k in ('all','rough','mild','canoe')}
            for key,(family,z,y) in scores.items():
                base=accept(*z.T,policy['p'],policy['bound'])
                extra=masks[key]&accept(*z.T,cutoff,upper)
                grid=np.lib.stride_tricks.sliding_window_view(base|extra,9)
                pos=np.flatnonzero(grid.any(1))
                hit=pos+grid[pos].argmax(1)
                unique=np.unique(hit)
                for s in ('all',family):
                    r=totals[s]
                    r['yes']+=len(hit)
                    r['wrong']+=int((y[hit]>1.5).sum())
                    r['distinct']+=len(unique)
                    r['errors']+=int((y[unique]>1.5).sum())
            ok=totals['rough']['distinct']>=5 and all(totals[k]['wrong']<=q*totals[k]['yes']
                    for k,q in zip(('all','rough','mild','canoe'),(.03,.10,.05,.05)))
            rows.append(dict(p=float(cutoff),bound=upper,valid=ok,**totals))
    def order(r):
        a,b=r['rough'],r['all']
        return a['distinct']-a['errors'],b['yes']-b['wrong'],-b['wrong'],r['p'],r['bound']
    chosen=max([q for q in rows if q['valid']],key=order)
    (DOC/'context.json').write_text(json.dumps(dict(choice=chosen,grid=rows),indent=2)+'\n')
    files=[DOC/'context.json',DOC/'conditional-plan.md',ROOT/'training/context_refine110.py',DOC/'locked.sha256']
    (DOC/'context.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(ROOT))+'\n' for f in files))
    print(chosen)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dm',type=Path)
    p.add_argument('follow',type=Path)
    args=p.parse_args()
    calibrate(args.dm,args.follow)
