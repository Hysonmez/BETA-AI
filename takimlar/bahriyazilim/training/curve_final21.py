"""Secondary descriptive analysis only. No thresholds are saved into a model.
Scan a common set of cutoffs separately per archive. Each point on a curve
is a first-crossing policy. The retrospectively best points are not deployable.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from .final21 import (DOC,POINTS,Team,development,external,frozen,point_predictions,table)


def grid(pred,y,t):
    values=np.asarray(pred,dtype=float)
    if values.shape!=y.shape or values.ndim!=2 or values.shape[1]!=9 or y.shape!=t.shape:
        raise ValueError("unaligned target matrix")
    label=(y<=1.5)&(t<=.9000001)
    rows=[]
    for k in range(151):
        allowed=values<=k/100.
        slots=allowed.argmax(axis=1)
        yes=allowed.any(axis=1)
        hit=label[np.arange(len(y)),slots]&yes
        total=int(yes.sum())
        good=int(hit.sum())
        rows.append(dict(cut=k/100,offered=total,correct=good,wrong=total-good,
                         precision=good/total if total else None))
    return rows


def study(folder,path,archive):
    frozen()
    reference=list(csv.DictReader((archive/'requests.csv').open()))
    base=development() if path is None else external(path)[0]
    records=[]
    net=Team().tap.detector.net
    for i,(group,key,ix,_,_,_,h,y,t) in enumerate(base):
        if (group,key,ix)!=(reference[i]['group'],reference[i]['key'],int(reference[i]['ix'])):
            raise ValueError('different archive')
        records.append((point_predictions(h,net)[0],y,t))
    if len(records)!=len(reference):raise ValueError('different length')
    folder.mkdir(exist_ok=False,parents=True)
    points=[]
    nearest=[]
    y=np.stack([v[1] for v in records])
    t=np.stack([v[2] for v in records])
    for model in POINTS:
        z=np.stack([v[0][model] for v in records])
        rows=grid(z,y,t)
        points.extend(dict(method=model,**r) for r in rows)
        for suffix,idx in (('',150),('_pad',130)):
            ref=[int(r[model+suffix+'_result']) for r in reference]
            if (ref.count(1),ref.count(-1))!=(rows[idx]['correct'],rows[idx]['wrong']):
                raise RuntimeError('original control mismatch')
        for other in ('cautious','adaptive'):
            ref=[int(r[other+'_result']) for r in reference]
            wrong=ref.count(-1)
            good=ref.count(1)
            # Both views deliberately favour the comparator, a generous in-sample bound.
            permitted=[r for r in rows if r['wrong']<=wrong]
            by_errors=min(permitted,key=lambda r:(-r['correct'],r['wrong'],r['cut'])) if permitted else None
            eligible=[r for r in rows if r['correct']>=good]
            by_hits=min(eligible,key=lambda r:(r['wrong'],-r['correct'],r['cut'])) if eligible else None
            for criterion,pick in [('max_correct',by_errors),('min_wrong',by_hits)]:
                empty=dict.fromkeys(rows[0])
                nearest.append(dict(profile=other,ref_good=good,ref_bad=wrong,method=model,
                                    criterion=criterion,**(pick or empty)))
    table(folder/'curve.csv',points)
    table(folder/'bounds.csv',nearest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('archive',type=Path)
    p.add_argument('--external',type=Path)
    a=p.parse_args()
    study(a.out,a.external,a.archive)
