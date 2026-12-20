"""Batch-one causal replay. Selection is final before the label becomes visible."""
import argparse,json,platform,hashlib
from pathlib import Path
from dataclasses import replace
import numpy as np
import onnxruntime as ort
from src.wave17 import Planner,Settings,ROOT,DOC
from . import replay16 as baseline
from .blind17 import GROUPS as NEW,streams as isolated
OLD=baseline.ALL
METHODS=('v14','v16','v17','static','control')
def app(method):
    if method=='v14':return baseline.Old(baseline.Candidate())
    if method=='v16':return baseline.Planner()
    if method=='v17':return Planner()
    if method=='static':return Planner(replace(Settings.load(),adaptive=False))
    if method=='control':return Planner(replace(Settings.load(),seeds=(1700,)))
    raise ValueError(method)
def cases(group):
    return isolated(group) if group in NEW else baseline.streams(group)
def verify():
    lock=DOC/'locked.sha256'
    for line in lock.read_text().splitlines():
        digest,name=line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError(name)
    return hashlib.sha256(lock.read_bytes()).hexdigest()
def run(out,methods,groups):
    lock=verify() if any(g in NEW for g in groups) else None
    out.mkdir(parents=True,exist_ok=False)
    trace={}
    meta=dict(machine=platform.machine(),numpy=np.__version__,runtime=ort.__version__,python=platform.python_version(),
              engine='CPUExecutionProvider',lock=lock,summary={})
    for name in methods:
        obj=app(name)
        for g in groups:
            parts=[]
            for key,ix,x,y,t in cases(g):
                rows=baseline.series(obj,key,ix,x,y,t)
                trace[f'{name}.{g}.{key}']=rows
                parts.append(rows)
            r=baseline.describe(np.concatenate(parts))
            meta['summary'][name+'.'+g]=r
            print(name,g,r['n'],round(r['gain'],3),r['correct'],r['wrong'],r['late'],round(r['p95_ms'],3),flush=True)
            np.savez_compressed(out/'trace.npz',**trace)
            (out/'metrics.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--methods',choices=METHODS,nargs='+',default=['v17'])
    p.add_argument('--groups',choices=OLD+NEW,nargs='+',default=OLD)
    a=p.parse_args()
    run(a.out,a.methods,a.groups)
