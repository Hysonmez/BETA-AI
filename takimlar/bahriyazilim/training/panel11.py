"""Offline, self-contained inspection of every held-out selection."""
from .score11 import read
from src.task import ROOT
from src.quality11 import Scorer
import json

def build():
    base=ROOT/'docs/evidence11'
    report=json.loads((base/'quality11-confirm-cpu.json').read_text())
    probes=json.loads((base/'quality11-confirm-cpu-probes.json').read_text())
    items=[]
    net=Scorer()
    for i in (12,13):
        for ix,t,v,r,y,total in read(i):
            p=probes[len(items)]
            if (p['i'],p['ix'],p['index']['neural'])!=(i,ix,net.choose(t,v,r).index):
                raise ValueError('probe mismatch')
            items.append(dict(trip=i,n=ix+1,j=p['index']['neural'],b=p['index']['slow'],
                  t=(1000*t).round(0).astype(int).tolist(),err=y.round(6).tolist(),
                  score=[round(a,5) for a in p['score']]))
    payload=dict(items=items,methods=report['all']['methods'])
    source=(ROOT/'web/deney11.template').read_text()
    (ROOT/'STABIL-V11.html').write_text(source.replace('@@PAYLOAD@@',json.dumps(payload,allow_nan=False)))
if __name__=='__main__':
    build()
