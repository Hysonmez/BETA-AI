"""Evaluate optional strip matches on a replay, without changing alarm decisions."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from saha_v5 import load_stream, CNN, PatternStart, Surface, SurfaceTracker, summarize
from sureklilik import LineSupport


def evaluate(model, source, partial):
    images,times,span,limit=load_stream(source)
    ref=PatternStart() if partial else Surface()
    support=LineSupport()
    tracker=SurfaceTracker(limit)
    rows,extra=[],[]
    before=model.calls
    for image,stamp in zip(images,times):
        t=float(stamp)
        if not ref.ready:
            ref.add(image,t)
            continue
        start=time.perf_counter()
        r=tracker.update(t,*ref.measure(model,image,span,t))
        aux=support.observe(image,r,span,t,ref.info)
        r['ms']=(time.perf_counter()-start)*1000
        if aux is not None:
            assert r['cm'] is None
            extra.append([r['t'],aux])
        rows.append(r)
    if not rows or model.calls-before!=len(rows):
        raise RuntimeError('Eksik veri veya eksik çıkarım')
    report=summarize(rows)
    report.update(ek=extra, mod='v51' if partial else 'v5', motor=model.mode)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--motor',choices=('tidl8','cpu'),default='cpu')
    p.add_argument('--kuru',nargs='+',type=Path,default=[])
    p.add_argument('--kismi',nargs='+',type=Path,default=[])
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    net=CNN(args.motor)
    out={}
    for partial,paths in ((False,args.kuru),(True,args.kismi)):
        for path in paths:
            if path.stem in out:
                raise ValueError('Aynı kayıt adı')
            result=evaluate(net,path,partial)
            out[path.stem]=result
            print(path.stem,result['okunan'],len(result['ek']),result['ilk'],flush=True)
    if not out:
        p.error('En az bir kayıt belirtin.')
    args.out.write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
