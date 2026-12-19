"""Simulated sensor disturbances. Never described as real sea or card events."""
from src.task import ROOT
from src.live10 import blocks
from src.profile10 import monitor
from src.predict09 import Candidate
import json,numpy as np
def experiment():
    net=Candidate()
    rng=np.random.default_rng(332)
    results={}
    for condition in ['gap','range','nan','freeze','clock']:
        recover=[]
        for trial in range(20):
            n=1100
            a=rng.normal(0,.015,(n,6));a[:,2]+=9.81
            t=np.arange(n)/100
            j=400+trial*5
            if condition=='gap':t[j:]+=.2
            if condition=='range':a[j,5]=250
            if condition=='nan':a[j,2]=np.nan
            if condition=='freeze':a[j:j+26]=a[j]
            if condition=='clock':t[j]=t[j-1]
            events=list(monitor(blocks(zip(t,a)),net))
            faults=[r for r in events if r['state']=='reset']
            if not faults:raise RuntimeError('undetected '+condition)
            start=faults[-1]['t']
            resumed=next(r for r in events if r['t']>start and r['state']=='selected')
            if resumed['past'] or resumed['t']-start<3.99:raise RuntimeError('early resume')
            recover.append(resumed['t']-start)
        results[condition]=dict(detected=len(recover),median_resume_s=float(np.median(recover)),max_resume_s=max(recover))
    return results
if __name__=='__main__':
    out=experiment()
    print(out)
    (ROOT/'run').mkdir(exist_ok=True)
    (ROOT/'run/faults10.json').write_text(json.dumps(out,indent=2)+'\n')
