"""Cross-check 345 archived, unlabeled timing tensors across hardware."""
import argparse
import json
from pathlib import Path
import numpy as np
from compare_ti16 import check_log, check


def validation_set(base, board=False):
    base=Path(base)
    loaded={}
    for name in ('cpu','tidl16','tidl8'):
        with np.load(base/(name+'.npz'),allow_pickle=False) as z:
            raw=z['raw'].astype(float)
            times=z['times_ms'].astype(float)
        meta=json.loads((base/(name+'.json')).read_text())
        if raw.shape!=(345,30) or times.shape!=(345,) or not np.isfinite(raw).all() or not np.isfinite(times).all():
            raise ValueError('invalid data')
        if len(np.unique(raw,axis=0))!=meta['distinct'] or np.any(times<=0):
            raise ValueError('bad timing or distinct count')
        if name!='cpu':
            check(loaded['cpu'][0],meta)
            check_log((base if board else base.parent)/(name+'.log'),9 if meta['stage']=='conv' else 10)
        loaded[name]=(meta,raw,times)
    return loaded


def summarize(loaded, sim=None):
    y=loaded['cpu'][1]
    result={}
    for key,(meta,p,t) in loaded.items():
        if sim is not None:
            check(meta,sim[key][0])
        d=np.abs(p-y)
        result[key]=dict(engine=key, runtime=meta['runtime'], n=len(p), distinct=meta['distinct'],
                         repeat_max=meta['repeat_max'], raw_mae=float(d.mean()), raw_max=float(d.max()),
                         per_output_head_mae=d.reshape(len(p),3,10).mean((0,2)).tolist(),
                         argmin10_matches=int(np.sum(np.argmin(p[:,:10],axis=1)==np.argmin(y[:,:10],axis=1))),
                         first_is_min_matches=int(np.sum((p[:,:10].argmin(1)==0)==(y[:,:10].argmin(1)==0))),
                         input_sha256=meta['input_sha256'],model_sha256=meta['model_sha256'],
                         artifact_sha256=meta.get('artifacts'))
        if sim is not None:
            delta=np.abs(p-sim[key][1])
            result[key].update(board_x86_mae=float(delta.mean()),board_x86_max=float(delta.max()),
                               latency_ms_p50=float(np.median(t)),latency_ms_p95=float(np.percentile(t,95)))
            if key=='cpu' and delta.max()>2e-4:
                raise ValueError('CPU discrepancy')
    return result


def report(host, output, board=None):
    sim=validation_set(host)
    summary={'x86':summarize(sim)}
    if board is not None:
        summary['board']=summarize(validation_set(board,board=True),sim=sim)
    for platform,stats in summary.items():
        for mode,s in stats.items():
            print(platform,mode,s['distinct'],s['argmin10_matches'],s['first_is_min_matches'],
                  s['raw_mae'],s.get('latency_ms_p50'))
    Path(output).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('host')
    p.add_argument('output')
    p.add_argument('--board')
    report(**vars(p.parse_args()))
