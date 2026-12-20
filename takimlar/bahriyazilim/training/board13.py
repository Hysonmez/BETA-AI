"""Reconcile O1 recordings offline. Profiles and unprofiled timings are distinct."""
import hashlib
import json
import numpy as np
from src.quality11 import ROOT,pack,transform,features
from .score11 import read
from .live13 import report
BOARD=ROOT/'docs/denetim13/board'

def summary():
    def get(path):
        return json.loads((BOARD/path).read_text())
    events=[json.loads(t) for t in (BOARD/'events.jsonl').read_text().splitlines()]
    live=report(events)
    source=get('summary.json')
    for key,val in live.items():
        if isinstance(val,dict):
            for field,v in val.items():
                if isinstance(v,dict):
                    for stat,number in v.items():
                        np.testing.assert_allclose(number,source[key][field][stat])
                elif v!=source[key][field]:
                    raise ValueError('wrong count')
        elif val!=source[key]:
            raise ValueError('live summary mismatch')
    h=hashlib.sha256()
    windows=[]
    with np.load(ROOT/'model/quality11.npz') as z:
        scale=z['scale']
    for i in (12,13):
        for ix,t,v,g,y,_ in read(i):
            h.update(pack(transform(features(v,g),scale)).tobytes())
            windows.append((i,ix,y))
    model=hashlib.sha256((ROOT/'model/quality11.onnx').read_bytes()).hexdigest()
    base=get('cpu.json')['rows']
    engines={}
    for engine in ('cpu','tidl16','tidl8'):
        provider=('CPU' if engine=='cpu' else 'TIDL')+'ExecutionProvider'
        data=get(engine+'.json')
        raw=get(engine+'-kernels.json')
        if engine!='cpu':
            log=(BOARD/f'{engine}.txt').read_text()
            if 'Offloaded Nodes - 5, Total Nodes - 5' not in log:
                raise ValueError('no offload')
        if (data['input_sha256']!=h.hexdigest() or data['model_sha256']!=model or
                any(e['provider']!=provider for e in raw) or len(raw)!=(3 if engine=='cpu' else 1)*182
                or len(windows)!=len(data['rows']) or len(windows)!=182):
            raise ValueError('board evidence mismatch')
        diffs=[]
        wins=losses=flips=0
        for (i,ix,y),row,ref in zip(windows,data['rows'],base):
            if ((row['trip'],row['ix'])!=(i,ix) or len(row['score'])!=len(y)
                    or row['pick']!=np.argmin(row['score'])):
                raise ValueError('unmatched profile')
            diffs.extend(abs(np.array(row['score'])-ref['score']))
            a,b=row['pick'],ref['pick']
            flips+=int(a!=b)
            wins+=int(y[a]<y[b])
            losses+=int(y[a]>y[b])
        rounds=[get(f'{engine}-round{r}.json') for r in (1,2,3)]
        for rec in rounds:
            if rec['input_sha256']!=h.hexdigest() or rec['choices']!=[row['pick'] for row in data['rows']]:
                raise ValueError('different benchmark inputs or choices')
        timings={k:float(np.median([v['timings_ms'][k]['p95'] for v in rounds]))
                 for k in ('kernel','with_preprocessing')}
        engines[engine]=dict(kernel_events=len(raw),p95_ms=timings,flips=flips,wins=wins,
                             losses=losses,mae=float(np.mean(diffs)),peak=float(max(diffs)))
    return dict(live=live,engines=engines)
if __name__=='__main__':
    print(summary())
