"""Paired 30-second predictions. Whole time blocks stay within an uninterrupted run."""
from pathlib import Path
import argparse
import json
import numpy as np


def intervals(errors, baseline, block=30, reps=2000):
    n=len(errors)
    if n < 4*block:
        return None
    # Moving-block bootstrap, paired, deterministic. Descriptive only.
    rng=np.random.default_rng(73)
    diffs=errors-baseline
    means=[]
    for _ in range(reps):
        start=rng.integers(0,n-block+1,size=(n+block-1)//block)
        idx=(start[:,None]+np.arange(block)).ravel()[:n]
        means.append(diffs[idx].mean(0))
    return np.percentile(means,[2.5,97.5],axis=0).T.round(6).tolist()


def score(rows):
    for i,row in enumerate(rows):
        if not row or row.get('index')!=i:
            raise ValueError('Ardışık tek oturum bekleniyor')
    n=max(0,len(rows)-39)
    summary=dict(samples=len(rows),targets=n,block_s=30,
                 outside_training=sum(not r['in_range'] for r in rows),
                 last_mae=None,methods={})
    if not n:
        return summary
    def actual(r):
        return [r['temp'],r['rh']]
    y=np.asarray([actual(r) for r in rows[39:]],dtype=float)
    older=rows[9:-30]
    baseline=np.abs(np.asarray([actual(r) for r in older])-y)
    if not np.isfinite(baseline).all():
        raise ValueError('Geçersiz ölçüm')
    means=baseline.mean(0)
    summary['last_mae']=means.round(6).tolist()
    for name in ('pred72','pred_adaptive'):
        preds=np.asarray([r[name] for r in older],dtype=float)
        if preds.shape!=y.shape or not np.isfinite(preds).all():
            raise ValueError('Tahmin eksik')
        errors=np.abs(preds-y)
        mae=errors.mean(0)
        summary['methods'][name]=dict(mae=mae.round(6).tolist(),
            ratio=[round(float(v/b),5) if b>0 else None for v,b in zip(mae,means)],
            delta_mae=(mae-means).round(6).tolist(),
            delta_ci95=intervals(errors,baseline))
    return summary


def read(p):
    data=[json.loads(line) for line in Path(p).read_text().splitlines()]
    if not data or any(not .5<=b['t']-a['t']<=1.5 for a,b in zip(data,data[1:])):
        raise ValueError('Boş veya kesintili sensör kaydı')
    return score([x['air'] for x in data])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('files',nargs='+',type=Path)
    args=parser.parse_args()
    print(json.dumps({f.name:read(f) for f in args.files},indent=2,allow_nan=False))
