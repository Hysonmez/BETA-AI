"""Combine only verified, disjoint O1 worker files. Does not replace a missing result."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from .replay18 import DOC, GROUPS, COLS, NAMES, verify, describe18
from .analysis18 import compare

GROUP_ORDER=GROUPS+('novel',)


def collect(folder,destination):
    nested={}
    lock=verify()
    summary={}
    sources={}
    identity=None
    for unit in ('a','b','c','novel'):
        worker=folder/unit
        info=json.loads((worker/'metrics.json').read_text())
        fingerprint={k:v for k,v in info.items() if k!='summary'}
        if identity is None:
            identity=fingerprint
        if (identity!=fingerprint or identity['lock']!=lock or identity['columns']!=COLS or
                identity['machine']!='aarch64' or identity['engine']!='CPUExecutionProvider' or
                identity['board']!='O1-11'):
            raise ValueError('wrong board or model')
        if set(info['summary'])&set(summary):
            raise ValueError('duplicate group')
        summary.update(info['summary'])
        sources[unit]={name:hashlib.sha256((worker/name).read_bytes()).hexdigest()
                       for name in ('metrics.json','trace.npz')}
        with np.load(worker/'trace.npz',allow_pickle=False) as f:
            if set(f.files)&set(nested):
                raise ValueError('duplicate stream')
            nested.update({k:f[k] for k in f.files})
    if len(summary)!=len(GROUP_ORDER)*4:
        raise ValueError('incomplete replay')
    for g in GROUP_ORDER:
        tag='v18.'+g
        rows=np.concatenate([a for k,a in nested.items() if k.startswith(tag+'.')])
        stats=describe18(rows)
        for k,v in stats.items():
            if k=='models':
                if v!=summary[tag][k]:raise ValueError(k)
            else:
                np.testing.assert_allclose(v,summary[tag][k],rtol=1.e-9)
        print(g,len(rows),stats['models'],stats['correct'],stats['wrong'],stats['switches'])
    destination.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(destination/'trace.npz',**nested)
    manifest=dict(identity,sources=sources,summary=summary)
    (destination/'metrics.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    (destination.parent/'comparisons.csv').write_text(compare(nested))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,default=DOC/'board')
    a=p.parse_args()
    collect(a.folder,a.out)
