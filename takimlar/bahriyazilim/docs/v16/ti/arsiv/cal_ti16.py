"""Reproducible 96-row dynamic-range comparison. Fit only, no labels on target."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import shutil
import time

import numpy as np
import onnxruntime as ort

HERE=Path(__file__).resolve().parent
OPTIONS=[(family,k) for family in ('original','extreme') for k in (1,2,4)]


def pad(x):
    out=np.zeros((len(x),16,4,16),dtype='f')
    out[:,:,:,1:11]=x
    return out


def prepare(root):
    root=Path(root)
    dest=root/'accuracy'
    src=root/'width/wide/model.onnx'
    dest.mkdir(parents=True,exist_ok=False)
    x=np.load(root/'inputs/range.npy',allow_pickle=False)
    dev=np.load(root/'inputs/probe14.npy',allow_pickle=False)
    assert x.shape==(192,16,4,10) and dev.shape==(128,16,4,10)
    np.save(dest/'development.npy',pad(dev))
    for family,k in OPTIONS:
        name=family+str(k)
        work=dest/name
        work.mkdir()
        cfg=x[:96] if family=='original' else x[96:]
        np.save(work/'cal.npy',pad(cfg)*k)
        shutil.copy(src,work/'model.onnx')
    shutil.copy(HERE/'cal_ti16.py',dest)
    shutil.copy(HERE.parent/'compile_range_ti16.py',dest/'compile_ti16.py')
    print('prepared',dest)


def execute(root,stage):
    root=Path(root).resolve()
    work=root/stage
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    x=np.load(root/'development.npy',allow_pickle=False)
    for engine in ('cpu','tidl16'):
        eps=['CPUExecutionProvider']
        options=[{}]
        if engine!='cpu':
            eps.insert(0,'TIDLExecutionProvider')
            options.insert(0,dict(debug_level=0,artifacts_folder=str(work/engine),tidl_tools_path=os.environ['TIDL_TOOLS_PATH']))
        session=ort.InferenceSession(str(work/'model.onnx'),sess_options=opt,providers=eps,provider_options=options)
        session.disable_fallback()
        if session.get_providers()[0]!=eps[0]:
            raise RuntimeError('wrong engine')
        def run(a):
            return np.stack([session.run(None,{'x':row[None]})[0][0,:,0,1].copy() for row in a])
        y=run(x)
        repeat=run(x[::-1])[::-1]
        if not np.isfinite(y).all() or not np.array_equal(y,repeat):
            raise RuntimeError('invalid or nonrepeatable result')
        np.save(work/(engine+'.npy'),y)
        del session
    print('VERIFIED',stage,flush=True)


def select(root,out):
    root=Path(root)
    out=Path(out)
    rows=[]
    for family,k in OPTIONS:
        name=family+str(k)
        d=root/name
        if not (d/'tidl16.npy').exists():
            raise RuntimeError('missing '+name)
        cpu,y=[np.load(d/(s+'.npy'),allow_pickle=False) for s in ('cpu','tidl16')]
        if y.shape!=(128,30) or cpu.shape!=y.shape:
            raise ValueError(name)
        if not np.array_equal(cpu,np.load(root/'original1/cpu.npy',allow_pickle=False)):
            raise ValueError('different CPU references')
        delta=abs(cpu.astype(float)-y)
        rows.append(dict(candidate=name,rows=96,multiplier=k,distinct=len(np.unique(y,axis=0)),
                    max_abs=float(delta.max()),mae=float(delta.mean()),logit_max_abs=float(delta[:,10:20].max()),
                    movement_max_abs=float(delta[:,:10].max()),
                    argmin10=int((cpu[:,:10].argmin(1)==y[:,:10].argmin(1)).sum()),
                    cal_sha256=hashlib.sha256((d/'cal.npy').read_bytes()).hexdigest()))
    ranked=sorted(rows,key=lambda r:(-r['distinct'],r['max_abs'],r['mae'],r['candidate']))
    for row in ranked:
        print(row['candidate'],row['max_abs'],row['mae'],row['argmin10'])
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(ranked)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root')
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true')
    g.add_argument('--execute')
    g.add_argument('--select')
    args=p.parse_args()
    if args.prepare:prepare(args.root)
    elif args.execute:execute(args.root,args.execute)
    else:select(args.root,args.select)
