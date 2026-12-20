"""Re-run V1.2 and compare event identities, scoring counts and cross-IMU readings."""
import json
import argparse
import numpy as np
from pathlib import Path
from .eval12 import ROOT, GROUPS, LIMIT, evaluate
from .jury11 import verify

def validate(result):
    reference=json.loads((ROOT/'docs/results12.json').read_text())
    for g,byname in result.items():
        for name,test in byname.items():
            for field in ('counts','trips'):
                if json.loads(json.dumps(test[field]))!=reference[g][name][field]:
                    raise ValueError(f'counts differ in {g} {name} {field}')
        records=byname['adaptive-0']['rows']
        wanted=reference[g]['adaptive-0']['rows']
        if len(records)!=len(wanted):
            raise ValueError('number of rows')
        for a,b in zip(records,wanted):
            for field in ('primary','primary_slot','trip','origin','provisional','target','confirmed'):
                if a.get(field)!=b.get(field):
                    raise ValueError(f'event mismatch {field}')

def cross(result):
    proof={}
    for group,tests in result.items():
        records=tests['adaptive-0']['rows']
        matches=[]
        for row in records:
            if not row['provisional']:continue
            i=row['trip']
            with np.load(ROOT/'data'/f'motion11-{i}.npz',allow_pickle=False) as z:
                n,=np.flatnonzero(z['ix']==row['origin'])
                j=row['slot']
                if abs(z['speed'][n,j]-row['actual'])>1.e-4:
                    raise ValueError('target mismatch')
                audit=[float(z[k][n,j]) for k in ('imu2','imu3')]
            matches.append(dict(trip=i,request=int(n)+1,kept=row['confirmed'],
                                main=row['actual'],other=audit))
        kept=[r for r in matches if r['kept']]
        both=[r for r in kept if min(r['other'])>=0]
        ok=sum(max(r['other'])<=LIMIT for r in both)
        print(group,'ek öneri',len(kept),'iki IMU ile eşleşen',len(both),'ikisi de sınır içinde',ok)
        proof[group]=dict(confirmed=len(kept),matched=len(both),agree=ok,candidates=matches)
    return proof

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    p.add_argument('--out',type=Path,default=ROOT/'run/uyum12')
    args=p.parse_args()
    verify(ROOT/'docs/plan12.sha256')
    args.out.mkdir(parents=True,exist_ok=True)
    modes=['adaptive','static','threshold'] if args.full else ['adaptive']
    phases=[0,10,20,30,40] if args.full else [0]
    result=evaluate(GROUPS,modes,phases)
    (args.out/'replay.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (args.out/'cross.json').write_text(json.dumps(cross(result),indent=2,allow_nan=False)+'\n')
    validate(result)
    print('V1.2 kararları ve sayımları eşleşti.')

if __name__=='__main__':main()
