"""Check externally held-out outcomes against the source packet stream, independently of planner labels."""
import argparse,csv,json,math
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .study20 import DOC,NEW,STUDY,verify,study
from .import_voyage20 import segments,voyages
from .replay20 import Team
from .continuous110 import continuous
from .clock20 import audit
from src.upgrade20 import Delivery

def records():
    for k,ix,t,x in continuous():
        for i in ix:
            r=int(i-19)*10
            yield ('prior',k,int(i)),x[r:r+300],t[r:r+300]
    for k,t,x in voyages(NEW):
        for a,b in segments(t):
            for r in range(a,b-299,500):
                yield ('new',k,r),x[r:r+300],t[r:r+300]

def outcomes(folder):
    with (folder/'requests.csv').open() as f:
        return {(r['group'],r['key'],int(r['ix'])):r for r in csv.DictReader(f) if r['group'] in ('prior','new')}

def examine(data):
    tables={n:outcomes(data/n) for n,_,_ in STUDY}
    found=set()
    reference={'new':{},'prior':{}}
    team=Team()
    for key,x,t in records():
        if key in found or len(t)!=300:raise ValueError('missing or duplicate trajectory')
        found.add(key)
        p=reference[key[0]]
        def inc(k,x=1):p[k]=p.get(k,0)+int(x)
        inc('requests')
        y=np.linalg.norm(x[:,:3].astype('d').reshape(30,30),axis=1)/np.sqrt(10)
        truth=y[21:30]
        good=(truth<=1.5)&(t[219::10]-t[219]<=900000100)
        inc('reachable',good.any())
        inc('calm_slots',good.sum())
        eligible=False
        for j in range(9):
            if np.median(y[j:j+20])<3. or y[j+19]>6:continue
            inc('eligible')
            inc('eligible_calm',good[j])
            eligible=eligible or good[j]
            d=team.detector.infer(x[j*10:j*10+200])
            inc('calm_pass_score',good[j] and d['score']>=team.detector.cut)
            inc('calm_pass_margin',good[j] and d['upper']<=1.5)
            inc('calm_pass_both',good[j] and d['permit'])
        inc('reachable_in_gate',eligible)
        for name,table in tables.items():
            r=table[key]
            j,b=int(r['slot']),int(r['base_slot'])
            if not (0<=j<9 and 0<=b<9):raise ValueError('alignment')
            np.testing.assert_allclose([float(r[k]) for k in ('first','rms','passive_rms','base_rms')],
                [truth[0],truth[j],truth[b],truth[b]],rtol=.00002,atol=.00002)
            if [int(r[k]) for k in ('reachable','ok','base_ok')]!=[good.any(),good[j],good[b]]:
                raise ValueError('truth')
            if int(r['yes']) and float(r['upper'])>1.5:raise ValueError('unbounded')
    if any(set(t)!=found for t in tables.values()):raise ValueError('missing intervals')
    return reference

def check(all_runs=False):
    root=DOC/'study'
    if verify()!=(root/'lock.txt').read_text().strip():raise ValueError('policy mismatch')
    result=examine(root)
    result['clock']=audit(Delivery)
    ref=DOC/'audit.json'
    if ref.exists() and json.loads(ref.read_text())!=result:raise ValueError('check changed')
    print(json.dumps(result,indent=2))
    if all_runs:
        with TemporaryDirectory() as d:
            study(Path(d)/'out')
            for name,_,_ in STUDY:
                def take(p):
                    with (p/name/'requests.csv').open() as f:
                        return [tuple(r[k] for k in ['group','key','ix','slot','yes','ok',
                            'base_slot','base_yes','reachable','origin']) for r in csv.DictReader(f)]
                if take(root)!=take(Path(d)/'out'):raise ValueError('changed decisions in '+name)
        print('Verified all six traces.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    check(p.parse_args().full)
