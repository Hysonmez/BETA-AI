"""One-sided, voyage-calibrated prediction band. No labels needed during inference."""
import math
from .mission import ROOT, LIMIT
RULE=ROOT/'model/band07.json'

def scale(mu, cfg):
    a,b=cfg['floor'],cfg['slope']
    if not all(math.isfinite(v) and v>=0 for v in (mu,a,b)) or not a:
        raise ValueError('Invalid scale')
    return a+b*mu

def advise(estimate,cfg):
    q=cfg['quantile']
    if not math.isfinite(q) or q<0:raise ValueError('Invalid margin')
    upper=estimate+q*scale(estimate,cfg)
    if not math.isfinite(upper):raise ValueError('Overflow')
    return dict(upper=upper,decision='oner' if upper<=LIMIT else 'temkinli')

def monitor(rows,cfg):
    for raw in rows:
        task=raw.get('task',{})
        status=task.get('state')
        if raw.get('state')!='ok' or status not in ('idle','warming','wait','schedule'):
            advice={'decision':'askida'}
        elif status=='schedule':
            advice=advise(task['estimate_deg_s'],cfg)
        else:advice={'decision':'bekle' if status=='wait' else 'izle'}
        yield dict(raw,advice=advice)

if __name__=='__main__':
    import sys,json
    for row in monitor(map(json.loads,sys.stdin),json.loads(RULE.read_text())):
        print(json.dumps(row,allow_nan=False),flush=True)
