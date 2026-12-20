"""Retrospective simple gate, V18 slot fixed. Excludes unsupported frequencies."""
import argparse
from pathlib import Path
import json
import numpy as np

from src.hf19 import Predictor, ROOT
from src.wave17 import Network
from .replay18 import series, Team, cases
from .replay19 import clips
from .replay_hf19 import verify, write_csv
from .joint_hf19 import calibration, counts, merge


def cases18(dm,follow,pohang):
    timing=Team()
    for group,key,h,t,ix,ref in calibration(dm,follow,pohang):
        g,y,dt=ref
        end=(ix+1)*10
        x=h[end[:,None]+np.arange(-80,80)].astype('f')
        timed=series(timing,key,ix,g,y,dt)['v18']
        yield group,key,ix,g,y,dt,x,timed
    with np.load(ROOT/'docs/v18/board/trace.npz',allow_pickle=False) as saved:
        for group in ('prior','seen','holdout','legacy','fresh','canoe17'):
            for key,ix,g,y,dt in cases(group):
                pair=clips(group,key,ix,g,y,dt)
                if pair is None:
                    continue
                x=pair[0]
                timed=saved['v18.'+group+'.'+key]
                np.testing.assert_array_equal(timed[:,0],ix)
                yield group,key,ix,g,y,dt,x,timed


def audit(dm,follow,pohang,dest):
    lock=verify()
    wave=Network()
    p=Predictor()
    groups={}
    for group,k,ix,g,y,dt,x,clock in cases18(dm,follow,pohang):
        slots=clock[:,1].astype(int)
        rows=np.arange(len(ix))
        base=clock[:,2].astype(bool)
        past=g[rows[:,None],slots[:,None]+np.arange(20)]
        gyro=x[rows[:,None],10*slots[:,None]+np.arange(80)]
        hz=p.batch(gyro)
        mu=wave.infer(past)[:,0]
        joint=(mu<=1.5)&(hz['prob']>=.90)&(hz['upper']<=1.5)
        transition=np.square(g[:,:20].astype('d')).sum((1,2))/20>2.25
        gated=joint&(base|transition)
        strong=hz['offer']&(hz['upper']<=1.5)
        # No path may select a slot other than V18's.
        r=dict(group=group,key=k,n=len(ix),rough=int(transition.sum()))
        active=y[rows,slots]
        delay=dt[rows,slots]
        np.testing.assert_allclose(active,clock[:,6],atol=1.e-5)
        for name,mask in (('v18',base),('joint',joint),('gated',gated),
                          ('strong_or_gated',strong|gated),('rough_joint',joint&transition)):
            r.update({name+'_'+col:v for col,v in counts(mask,active,delay).items()})
        groups.setdefault(group,[]).append(r)
    totals={k:merge(v) for k,v in groups.items()}
    for k,r in totals.items():
        print(k,r['n'],[(name,r[name+'_correct'],r[name+'_wrong']) for name in
                        ('v18','joint','gated','strong_or_gated')])
    dest.mkdir(parents=True,exist_ok=False)
    write_csv(dest/'detail.csv',[r for v in groups.values() for r in v])
    (dest/'summary.json').write_text(json.dumps(dict(lock=lock,groups=totals),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('dm','follow','pohang','dest'):
        parser.add_argument(key,type=Path)
    audit(**vars(parser.parse_args()))
