"""Verify the second-board hardware trace and demo events independently against the shipped runtime."""
from src.demo10 import Replay
from src.predict09 import Candidate, ROOT
from src.mission10 import Planner
import numpy as np,json,hashlib
D=ROOT/'docs/card10'
def run(path,demo=False):
    group=Planner(Candidate())
    sea=Replay(group.model)
    prev=None
    decisions=gaps=0
    diffs=[]
    gaps_s=[]
    def check(x,y):
        if isinstance(x,(int,float)) and isinstance(y,(int,float)):
            if not np.isclose(x,y,atol=3e-5,rtol=5e-5):raise AssertionError((x,y))
        elif isinstance(x,list):
            assert len(x)==len(y)
            for a,b in zip(x,y):check(a,b)
        elif isinstance(x,dict):
            for k in x:check(x[k],y[k])
        elif x!=y:raise AssertionError((x,y))
    for i,line in enumerate(path.open(),1):
        row=json.loads(line)
        if 'fault' in row:
            group.reset()
            prev=None
            gaps+=1
            continue
        t=row['t']
        if prev is not None:gaps_s.append(t-prev)
        prev=t
        event=group.push(t,row['g'],row['rms'])
        check(event,row['event'] if demo else row)
        if event['state']=='selected':decisions+=1
        if event['state']=='reset':gaps+=1
        if demo:
            assert row['seq']==i and row['board']=='o1-05' and row['source']=='ICM-20948'
            check(sea.step(),row['recorded'])
    out=dict(count=i,selected=decisions,resets=gaps,max_gap=max(gaps_s),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if demo:
        assert 730<=i<=780 and gaps==0
        out.update(done=sea.done,first=sea.first/sea.done,threshold=sea.observed/sea.done,chosen=sea.chosen/sea.done)
    else:
        ref=json.loads((D/'live.json').read_text())
        assert (ref['decisions'],ref['resets'])==(decisions,gaps)
        out.update(elapsed=ref['elapsed'],peak_temp=max(max(z['temp'].values()) for z in ref['snapshots']),
                   peak_rss=max(z['rss_mib'] for z in ref['snapshots']),core=ref['cpu_core_pct'],miss=ref['compute_misses'])
    return out
if __name__=='__main__':
    report={}
    for name in ['live','take']:
        report[name]=run(D/(name+'.jsonl'),name=='take')
    print(report)
    (ROOT/'docs/live10.json').write_text(json.dumps(report,indent=2)+'\n')
