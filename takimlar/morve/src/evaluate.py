"""Offline challenge-01 entry point. Target values are never passed to the predictor."""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import time
from predict import load_rows, load_bundle, inputs, infer, metrics, BASES, baselines, HISTORY


def evaluate(path,bundle):
    with (path/'etiketler.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=['dosya_adi','deger']:
            raise ValueError('Unexpected label schema')
        labels=list(reader)
    seen=set()
    errors=[]
    refs={k:[] for k in BASES}
    ms=[]
    for rec in labels:
        filename=rec['dosya_adi']
        if not re.fullmatch(r'[a-z0-9_-]+\.csv',filename) or filename in seen:
            raise ValueError('Unsafe or repeated sample')
        seen.add(filename)
        rows=load_rows(path/'ornekler'/filename)
        if len(rows)!=HISTORY+1:
            raise ValueError('Expected exactly eleven past and present readings')
        start=time.perf_counter_ns()
        x=inputs(rows)
        if x is None or x['all'] is None:
            raise ValueError('Invalid sample')
        y=infer(bundle['models']['30'],x,30)
        ms.append((time.perf_counter_ns()-start)/1e6)
        truth=float(rec['deger'])
        if not math.isfinite(truth):
            raise ValueError('Invalid label')
        errors.append(y-truth)
        for k,v in baselines(x,30).items():
            refs[k].append(v-truth)
    if seen!={f.name for f in (path/'ornekler').glob('*.csv')}:
        raise ValueError('Input and label files differ')
    s=metrics(errors)
    ref=min(metrics(e)['mae'] for e in refs.values())
    extra={'rmse_30_C':s['rmse'],'p95_abs_30_C':s['p95'],'best_simple_30_C':ref}
    if ref>0:
        extra['gain_30_pct']=100*(1-s['mae']/ref)
    label='MAE_30s_C' if bundle['stage']=='validation_locked' else 'PILOT_last_MAE_30s_C'
    return dict(metrik_adi=label,metrik_degeri=s['mae'],ornek_sayisi=s['n'],
                gecikme_ort_ms=metrics(ms)['mae'],gecikme_p95_ms=metrics(ms)['p95'],ek_metrikler=extra)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('test',type=Path)
    ap.add_argument('model',type=Path)
    ap.add_argument('out',type=Path)
    a=ap.parse_args()
    result=evaluate(a.test,load_bundle(a.model))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'sonuc.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(result['metrik_adi'], result['metrik_degeri'])
