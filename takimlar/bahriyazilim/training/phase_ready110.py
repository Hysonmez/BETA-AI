"""Development-only calibration, grouping all phases within 10-sample bins."""
import argparse,json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from .fit_refine110 import segments
from .cal_ready110 import sha,verify
from src.ready110 import ROOT,DOC,MODEL,GAP,approve


def prepare(dm,follow):
    op=ort.SessionOptions()
    op.inter_op_num_threads=op.intra_op_num_threads=1
    engine=ort.InferenceSession((MODEL/'ready.onnx').read_bytes(),op,providers=['CPUExecutionProvider'])
    records=[]
    for group,key,h in segments(dm,follow,'cal'):
        h=h[:int(len(h)*.60)]
        end=np.arange(208,len(h)-GAP-9)
        z=[]
        for j in np.array_split(end,(len(end)+511)//512):
            x=h[j[:,None]+np.arange(-200,0)]
            z.append(engine.run(None,{'raw':x})[0])
        z=np.vstack(z).astype('d')
        z[:,2]=np.clip(z[:,2],0,1)
        y=np.sqrt(np.square(h[end[:,None]+GAP+np.arange(10),:3].astype('d')).sum(2).mean(1))
        records.append((group,key,z,y))
    return records


def stats(records,rule,strict):
    out={}
    for group,key,z,y in records:
        choice=approve(*z.T,rule)|approve(*z.T,strict)
        grid=np.lib.stride_tricks.sliding_window_view(choice,81)[:,::10]
        i=np.flatnonzero(grid.any(1))
        hit=i+10*grid[i].argmax(1)
        bad=y[hit]>1.50
        row=dict(n=len(grid),yes=len(hit),wrong=int(bad.sum()),
                 blocks=len(np.unique(hit//10)),errors=len(np.unique(hit[bad]//10)))
        for part in ('all',group):
            q=out.setdefault(part,dict.fromkeys(row,0))
            for k,v in row.items():
                q[k]+=v
    return out


def choose(records,watch=False,strict=None):
    total,per,minimum=(.05,.10,10) if watch else (.01,.02,5)
    trials=[]
    probs=list(range(90,100))
    if watch:
        probs=[50,60,70]+list(range(75,90))+probs
    for p in [i/100 for i in probs]+[.995,.999]:
        for maximum in (1.5,1.4,1.3,1.2,1.1,1.):
            rule=dict(p=p,maximum=maximum)
            t=stats(records,rule,strict)
            ok=t['rough']['blocks']>=1
            for g,v in t.items():
                limit=total if g=='all' else per
                ok=ok and v['wrong']<=limit*v['yes'] and v['errors']<=limit*v['blocks']
            trials.append(dict(policy=rule,valid=ok,**t))
    def order(r):
        a,b=r['rough'],r['all']
        return a['blocks']-a['errors'],b['yes']-b['wrong'],-b['wrong'],r['policy']['p'],-r['policy']['maximum']
    good=[q for q in trials if q['valid']]
    win=max(good,key=order) if good else dict(policy=None,valid=False,**stats(records,None,strict))
    return dict(winner=win,eligible=len(good),minimum=minimum,
                limited=win['rough']['blocks']<minimum,trials=trials)


def run(dm,follow):
    records=prepare(dm,follow)
    a=choose(records)
    offer=a['winner']['policy']
    b=choose(records,True,offer)
    watch=b['winner']['policy']
    meta=dict(offer=offer,watch=watch,gap=GAP,sha256=sha(MODEL/'ready.onnx'))
    (MODEL/'policy.json').write_text(json.dumps(meta,indent=2)+'\n')
    (DOC/'phases.json').write_text(json.dumps(dict(offer=a,watch=b),indent=2)+'\n')
    files=[DOC/'plan.md',DOC/'phase-plan.md',DOC/'calibration.json',DOC/'phases.json',DOC/'export.json',
           MODEL/'ready.onnx',MODEL/'policy.json',ROOT/'src/ready110.py',ROOT/'training/fit_ready110.py',
           ROOT/'training/fit_refine110.py',ROOT/'training/cal_ready110.py',ROOT/'training/phase_ready110.py']
    (DOC/'lock.sha256').write_text(''.join(sha(f)+'  '+str(f.relative_to(ROOT))+'\n' for f in files))
    verify()
    for row in (a,b):
        print(row['limited'],row['eligible'],row['winner'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dm',type=Path)
    p.add_argument('follow',type=Path)
    args=p.parse_args()
    run(args.dm,args.follow)
