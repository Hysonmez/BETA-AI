"""Compare forecasts and delayed validation. Secondary IMUs are audits, not inputs."""
from src.archive11 import Archive,LIMIT
from src.evaluate10 import Candidate,Planner,choose,ROOT
from .score11 import GROUPS
import json, numpy as np


def audit(rows):
    accepted=[r for r in rows if r['retained']]
    checks={}
    for label in ('imu2','imu3'):
        matched=[r[label] for r in accepted if r[label]>=0]
        checks[label]=dict(matched=len(matched),within=sum(v<=LIMIT for v in matched))
    return dict(requests=len(rows),forecasts=sum(r['suggested'] for r in rows),
                wrong_forecasts=sum(r['wrong'] for r in rows),
                feasible_nominal=sum(r['possible'] for r in rows),
                retained=len(accepted),withheld=len(rows)-len(accepted),
                recovered=sum(not r['suggested'] for r in accepted),
                wait_ms=float(np.mean([r['ms'] for r in accepted])) if accepted else None,
                crosscheck=checks)

def evaluate(ids):
    model=Candidate()
    out={}
    all_rows=[]
    for i in ids:
        with np.load(ROOT/'data'/f'motion11-{i}.npz',allow_pickle=False) as z:
            d=dict(z)
        app=Planner(model)
        rows=[]
        for n,h in enumerate(d['g']):
            if n and d['ix'][n]-d['ix'][n-1]!=50:
                app.reset()
            forecast=choose(app,h)
            speeds=d['speed'][n]
            y=speeds[forecast['slot']]
            app.cal.observe(forecast['estimate'],y)
            suggested=forecast['decision']=='oner'
            row=dict(suggested=suggested,wrong=suggested and bool(y>LIMIT),
                     possible=bool(speeds.min()<=LIMIT),retained=False)
            buf=Archive()
            for t,speed in zip(d['t'][n],speeds):
                result=buf.add(t,speed)
                if buf.closed:
                    if result['state']=='retained':
                        j=result['index']
                        row.update(retained=True,ms=1000*result['elapsed'],
                                   imu2=float(d['imu2'][n,j]),imu3=float(d['imu3'][n,j]))
                    break
            rows.append(row)
        out[i]=dict(excluded=int(d['excluded']),**audit(rows))
        all_rows.extend(rows)
    return dict(trips=out,all=audit(all_rows))

if __name__=='__main__':
    import sys
    (ROOT/'run').mkdir(exist_ok=True)
    for g in sys.argv[1:]:
        data=evaluate(GROUPS[g])
        (ROOT/'run'/f'archive11-{g}.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        print(g,data['all'])
