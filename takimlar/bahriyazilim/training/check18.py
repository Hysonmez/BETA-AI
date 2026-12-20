"""Offline inspection and optional end-to-end reconstruction."""
import argparse,hashlib,json,tempfile
from pathlib import Path
import numpy as np
from src.ensemble18 import agreement
from .replay18 import DOC, GROUPS, COLS, NAMES, verify, run,cases,describe18
from .analysis18 import load,compare
from .panel17 import verify as verify17
from .collect18 import GROUP_ORDER


def audit(trace):
    info=json.loads((DOC/'board/metrics.json').read_text())
    if verify()!=info['lock'] or info['machine']!='aarch64' or info['columns']!=COLS:
        raise ValueError('bad provenance')
    expected=set()
    total=0
    with np.load(DOC.parent/'v17/board/trace.npz',allow_pickle=False) as historical:
        for group in GROUP_ORDER:
            rows=[]
            for key,ix,g,y,t in cases(group):
                tag='.'+group+'.'+key
                for name in (*NAMES,'v18'):
                    expected.add(name+tag)
                a=trace['v18'+tag]
                n=len(ix)
                total+=n
                if a.shape!=(n,len(COLS)) or not np.isfinite(a).all() or not (a[:,16]>=a[:,9]).all():
                    raise ValueError('bad diagnostics')
                for m in NAMES:
                    x=trace[m+tag]
                    verify17(x,ix,y,t,8)
                    if group!='novel' and m in ('v17','v16'):
                        np.testing.assert_array_equal(x[:,:3],historical[m+tag][:,:3])
                cube=np.stack([trace[m+tag] for m in NAMES],1)
                for i,r in enumerate(a):
                    model=int(r[10])
                    raw=cube[i,model,:9].copy()
                    veto=agreement(model,cube[i,:,1],cube[i,:,2])
                    if veto:raw[2]=0.
                    if r[15]!=veto or not np.array_equal(r[:9],raw):
                        raise ValueError('selection does not correspond to expert')
                rows.append(a)
            stats=describe18(np.concatenate(rows))
            for k,v in stats.items():
                stored=info['summary']['v18.'+group][k]
                if isinstance(v,dict):
                    if stored!=v:raise ValueError(k)
                else:np.testing.assert_allclose(v,stored,rtol=1.e-9)
    if expected!=set(trace) or total!=12496:
        raise ValueError('scope')
    if compare(trace)!=(DOC/'comparisons.csv').read_text():
        raise ValueError('counterfactuals')
    print('All models, same-slot guards, historical choices and feedback verified',total)


def parity(ref,other):
    if set(ref)!=set(other):
        raise ValueError('different keys')
    count=0
    maximum=0.
    for k,x in ref.items():
        y=other[k]
        discrete=[0,1,2,5,6,7,8]
        if k.startswith('v18.'):
            discrete.extend([10,11,13,15])
            count+=len(x)
            np.testing.assert_allclose(x[:,[12,14,18,19]],y[:,[12,14,18,19]],atol=1.e-6,rtol=1.e-6)
        np.testing.assert_array_equal(x[:,discrete],y[:,discrete],err_msg=k)
        np.testing.assert_allclose(x[:,3:5],y[:,3:5],atol=1.e-4,rtol=1.e-4,err_msg=k)
        maximum=max(maximum,float(abs(x[:,3:5]-y[:,3:5]).max()))
    print('O1 match',count,'routed choices and',3*count,'expert choices, max forecast difference',maximum)


def harness(trace):
    result=json.loads((DOC/'board/v18-durum.json').read_text())
    expected=json.loads((DOC/'board/metrics.json').read_text())['summary']['v18.legacy']
    report=result['sonuc']
    if result['durum']!='basarili' or report['ornek_sayisi']!=3286:
        raise ValueError('harness')
    np.testing.assert_allclose(report['metrik_degeri'],expected['gain'])
    for a,b in [('approved','yes'),('on_time_correct','correct'),('late','late'),('wrong','wrong'),('changes','switches'),('veto','veto')]:
        if report['ek_metrikler'][a]!=expected[b]:
            raise ValueError(a)
    with np.load(DOC/'board/official.npz',allow_pickle=False) as data:
        x=data['decisions']
    y=np.concatenate([trace['v18.legacy.'+k] for k,*_ in cases('legacy')])
    np.testing.assert_array_equal(x[:,[0,1,2,5,6,7,10,11,13,15]],y[:,[0,1,2,5,6,7,10,11,13,15]])
    print('Official harness and direct replay matched',len(x))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    ref=load([DOC/'board'])
    audit(ref)
    harness(ref)
    if args.full:
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)/'replay'
            run(folder,GROUP_ORDER,'local')
            parity(ref,load([folder]))
