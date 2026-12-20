"""Audit only observed errors. Outcomes and possible alternatives are never inputs."""
import csv
import io
import json
from pathlib import Path
from .replay17 import cases, OLD, NEW, DOC, verify
import numpy as np
from .replay16 import LIMIT, DEADLINE


def report():
    if verify() != json.loads((DOC/'board/metrics.json').read_text())['lock']:
        raise ValueError('unexpected model')
    counts={}
    rows=[]
    with np.load(DOC/'board/trace.npz',allow_pickle=False) as trace:
        for group in OLD+NEW:
            total=possible=reachable=selected=missed=high=margin=correct=wrong=0
            for key, ix, g, y, t in cases(group):
                v17=trace[f'v17.{group}.{key}']
                v16=trace[f'v16.{group}.{key}']
                for r in (v17,v16):
                    np.testing.assert_array_equal(r[:,0],ix)
                    np.testing.assert_array_equal(r[:,6],y[np.arange(len(r)),r[:,1].astype(int)])
                for i,row in enumerate(v17):
                    valid=(y[i]<=LIMIT)&(t[i]<=DEADLINE)
                    viable=valid[:9]
                    slot=int(row[1])
                    if slot>8 or slot<0 or row[7]>DEADLINE:
                        raise ValueError('unreachable choice')
                    total+=1
                    possible+=int(valid.any())
                    reachable+=int(viable.any())
                    if viable[slot]:
                        selected+=1
                        if row[2]:
                            correct+=1
                        elif row[3]>LIMIT:
                            high+=1
                        else:
                            margin+=1
                    elif viable.any():
                        missed+=1
                    if row[2] and row[6]>LIMIT:
                        wrong+=1
                        prev=v16[i]
                        before='cekimser' if not prev[2] else 'hatali' if prev[6]>LIMIT else 'dogru'
                        rows.append(dict(group=group,source=key,request=int(ix[i]),slot=slot,
                            wait_ms=round(1000*row[7],3),estimate=round(row[3],6),
                            upper=round(row[4],6),actual=round(row[6],6),excess=round(row[6]-LIMIT,6),
                            v16=before,eligible_before=int(viable[:slot].sum()),
                            eligible_after=int(viable[slot+1:].sum())))
            if reachable!=selected+missed or selected!=high+margin+correct:
                raise AssertionError('inconsistent totals')
            counts[group]=dict(requests=total,opportunities10=possible,opportunities9=reachable,
                 missed9=missed,good_slot=selected,high_estimate=high,margin=margin,correct=correct,wrong=wrong)
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return {'opportunities.json':json.dumps(counts,indent=2)+'\n','errors.csv':f.getvalue()}


if __name__=='__main__':
    for key,contents in report().items():
        if (DOC/'board'/key).read_text()!=contents:
            raise ValueError(key)
        print('Verified',key)
