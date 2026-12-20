"""Check all recorded request outcomes against labels and optional device replay."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from src.confirm17 import DOC,ROOT,DATA,SEEDS,WEIGHTS
from training.confirm17 import load,digest

def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def key(r):
    return tuple(r[x] for x in ('group','key','origin','method'))

def verify(path):
    ref=json.loads((path/'summary.json').read_text())
    assert ref['manifest']==digest(DATA/'manifest.json')
    assert ref['weights']==[digest(WEIGHTS/f'six-{k}.onnx') for k in SEEDS]
    rows=read(path/'decisions.csv')
    bykey={key(r):r for r in rows}
    assert len(rows)==len(bykey)==2774
    for rec in json.loads((DATA/'manifest.json').read_text()):
        x,ns,t,y,dt,ix=load(rec)
        for i,origin in enumerate(ix):
            for m in ('early10','confirm2'):
                r=bykey[rec['group'],rec['key'],str(origin),m]
                j=int(r['slot'])
                assert -1<=j<9
                assert int(r['opp'])==int(((y[i]<=1.5)&(dt[i]<=.9000001)).any())
                assert int(r['provisional'])==int(j>=0 and m=='confirm2')
                if j==-1:
                    assert r['state']=='no_candidate' and not r['p'] and r['passed']=='0'
                    continue
                if m=='confirm2':assert float(r['p_initial'])>=.5
                lead=int(t[i,j]-ns[i,(79 if m=='early10' else 87)+10*j])
                assert abs(float(r['lead_ms'])*1.e6-lead)<1.e-4
                y0=float(r['actual'])
                assert y0==y[i,j] and abs(float(r['delay_ms'])-dt[i,j]*1.e3)<1.e-6
                yes=(float(r['upper'])<=1.5 and float(r['p'])>=.90)
                assert yes==bool(int(r['offered']))
                assert int(r['error'])==int(yes and y0>1.5)
                assert int(r['late'])==int(yes and dt[i,j]>.9000001)
                assert int(r['correct'])==int(yes and y0<=1.5 and dt[i,j]<=.9000001)
                assert (r['state']=='within_budget')==bool(int(r['passed']))
                if r['passed']=='1':
                    assert yes and lead>=20_000_000 and float(r['compute_ms'])<20 and r['late']=='0'
    for name,item in ref['results'].items():
        label,m=name.split('.')
        part=[r for r in rows if label in (r['key'],r['group']) and r['method']==m]
        assert len(part)==item['n']
        for a,b in [('opportunities','opp'),('provisional','provisional'),('offered','offered'),('correct','correct'),('wrong','error'),('late','late'),('passed','passed')]:
            assert sum(int(r[b]) for r in part)==item[a]
        for a,b in [('passed_wrong','error'),('passed_correct','correct')]:
            assert sum(int(r[b])*int(r['passed']) for r in part)==item[a]
    with np.load(ROOT/'docs/v16/predictability/blocks.npz',allow_pickle=False) as z:
        special=bykey['prior','DMIAN-03','169','confirm2']
        target=169+2+int(special['slot'])
        assert target==172 and float(special['actual'])==z['3_speed'][target]
        assert all(0<z['3_'+s][target]<=1.5 for s in ('imu2','imu3','alt'))
    return bykey

def compare(reference,new):
    assert set(reference)==set(new)
    floating=('p_initial','p','median','upper')
    diff={a:0. for a in floating}
    altered=0
    for k,r in reference.items():
        q=new[k]
        for col in set(r)-set(floating)-{'state','passed','compute_ms'}:
            assert r[col]==q[col],(k,col,r[col],q[col])
        for col in floating:
            assert bool(r[col])==bool(q[col])
            if r[col]:
                diff[col]=max(abs(float(r[col])-float(q[col])),diff[col])
        altered+=r['passed']!=q['passed']
    assert max(diff.values())<.001
    return dict(decisions=len(reference),maximum_difference=diff,timing_status_changed=altered)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--compare',type=Path)
    a=p.parse_args()
    local=verify(DOC/'local')
    print('Checked 2774 recorded decisions')
    if a.compare:print(json.dumps(compare(local,verify(a.compare)),indent=2))
