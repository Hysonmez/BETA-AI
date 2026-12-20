"""Experimental V1.6 entry point for an isolated copy; never rewrites the contest entry."""
import argparse
import os
import json
import time
import numpy as np
from pathlib import Path
from .evaluate10 import ROOT, COUNTS, POHANG, UNSEEN, load, segment
from .stop16 import Planner, LIMIT

def evaluate(root,out):
    app=Planner()
    rows=[]
    for key in list(COUNTS)+['suffix-'+v for v in UNSEEN]:
        ix,t,G,Y=(load(root,key) if key in COUNTS else segment(root,key[7:])[:4])
        if np.any(np.diff(ix)<=0):raise ValueError('nonmonotonic requests')
        app.reset()
        for i,index in enumerate(ix):
            if i and key not in POHANG and index!=ix[i-1]+50:app.reset()
            start=time.perf_counter_ns()
            for j in range(app.cfg.cap+1):
                r=app.evaluate(G[i,j:j+20],j)
                if r['fallback']:raise RuntimeError('fallback in evaluation')
                if r['state']=='selected':break
            duration=(time.perf_counter_ns()-start)*1.e-6
            if r['state']!='selected':raise RuntimeError('no selection')
            value=float(Y[i,j])
            app.cal.observe(r['estimate'],value)
            rows.append(dict(key=key,ix=int(index),slot=int(j),yes=r['decision']=='oner',
                         mu=r['estimate'],upper=r['upper'],first=float(Y[i,0]),actual=value,
                         wait_s=float(t[i,19+j]-t[i,19]),cpu_ms=duration))
    if len(rows)!=3286:raise ValueError('unexpected sample count')
    def col(k):return np.array([r[k] for r in rows])
    a,b,d,yes,ms=[col(k) for k in ('first','actual','wait_s','yes','cpu_ms')]
    if not np.isfinite([a,b,d,ms]).all() or np.any(a<0) or np.any(b<0) or a.sum()<=0:raise ValueError('invalid set')
    late=d>.9000001
    metric=dict(metrik_adi='ilk_firsata_gore_acisal_hiz_azalmasi_yuzde',
        metrik_degeri=float(100*(1-b.sum()/a.sum())),ornek_sayisi=len(rows),
        gecikme_ort_ms=float(ms.mean()),gecikme_p95_ms=float(np.percentile(ms,95)),
        ek_metrikler=dict(mean_wait_s=float(d.mean()),approved=int(yes.sum()),
                         wrong=int((yes&(b>LIMIT)).sum()),late=int((yes&late).sum()),
                         on_time_correct=int((yes&(b<=LIMIT)&~late).sum())))
    out.mkdir(parents=True,exist_ok=True)
    for name,obj in [('kararlar',dict(model='V1.6/blend-1602',engine='CPU',rows=rows)),('sonuc',metric)]:
        (out/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    return metric

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path(os.getenv('CIKTI_DIZINI',ROOT/'run/results16')))
    a=p.parse_args()
    print(evaluate(Path(os.getenv('TEST_SETI',ROOT/'test-seti')),a.out))
