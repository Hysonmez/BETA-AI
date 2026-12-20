"""V0.6 motion-aware measurement advisory. No actuator commands."""
import json,math
from pathlib import Path
import numpy as np
from .task import ROOT,Scheduler,TaskModel,ready,vector_forecast

ANCHOR=191
LENGTH=205
LIMIT=1.5
RULE=ROOT/'model/reliability.json'

def advise(estimate,factor):
    if not math.isfinite(estimate) or estimate<0 or not math.isfinite(factor) or factor<0:
        raise ValueError('Invalid motion estimate')
    upper=estimate+factor*max(estimate,.2)
    return dict(upper=upper,decision='oner' if upper<=LIMIT else 'temkinli')

def first_ready(t,g,task):
    """Independent 20-history + at most 9 new readings. The evaluator passes no labels."""
    scheduler=Scheduler(task)
    for j in range(29):
        row=scheduler.push(float(t[j]),g[j],request=j==19)
        if row['state']=='reset':raise ValueError('Invalid clock or gyro')
        if row['state']=='schedule':
            return row['slot'],row['estimate_deg_s']
    raise ValueError('No decision')

def rule_slots(g,task):
    # Identical causal availability, separate ablations. Policies chosen on voyage 03.
    choices={}
    for j in range(10):
        win=g[j:j+20]
        norms=np.linalg.norm(win,axis=1)
        scale=np.sqrt(.04+(norms**2).mean())
        if 'observed' not in choices and (norms[-1]<=.75*scale or j==9):choices['observed']=j
        if 'linear' not in choices:
            pred=vector_forecast(win,task.params['w'])
            if ready(pred,np.array([scale]),j,('rank',.2)):choices['linear']=j
    return choices

def monitor(rows,factor):
    for raw in rows:
        row=dict(raw)
        task=row.get('task',{})
        if row.get('state')!='ok':row['advice']={'decision':'askida'}
        elif task.get('state')=='schedule':
            row['advice']=advise(float(task['estimate_deg_s']),factor)
        else:row['advice']={'decision':'bekle' if task.get('state')=='wait' else 'izle'}
        yield row

if __name__=='__main__':
    import sys
    factor=json.loads(RULE.read_text())['factor']
    for d in monitor((json.loads(s) for s in sys.stdin if s.strip()),factor):
        print(json.dumps(d,allow_nan=False),flush=True)
