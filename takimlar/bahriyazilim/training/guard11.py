"""Fault injection into the two recorded trips. No fabricated event is counted as field data."""
import json
from collections import Counter
import numpy as np
from src.task import ROOT
from src.quality11 import Scorer
from src.stream11 import PacketWindow,DEADLINE
from .score11 import read

CASES=('empty','two_packets','duplicate','reversed','nan_velocity','invalid_gyro',
       'imu_late','imu_future','late_packet','early_finish','stale_finish','model_error')

class Failure:
    def choose(self,*args):
        raise RuntimeError('injected provider failure')

def trial(net,t,v,r,case):
    q=PacketWindow(0.,Failure() if case=='model_error' else net)
    samples=[(s,a,b,s) for s,a,b in zip(t,v,r)]
    s,a,b,u=samples[0]
    if case=='empty': samples=[]
    if case=='two_packets': samples=samples[:2]
    if case=='duplicate': samples.insert(1,samples[0])
    if case=='reversed': samples.reverse()
    if case=='nan_velocity': samples[0]=(s,[0,np.nan,0],b,u)
    if case=='invalid_gyro': samples[0]=(s,a,-1,u)
    if case=='imu_late': samples[0]=(s,a,b,s-.120)
    if case=='imu_future': samples[0]=(s,a,b,s+.010)
    if case=='late_packet': samples.append((1.,a,b,1.))
    for s,a,b,u in samples:
        q.add(s,a,b,imu_stamp=u)
    clock={'early_finish':.75,'stale_finish':1.05}.get(case,DEADLINE)
    return q.finish(clock)

def run():
    net=Scorer()
    fault={case:Counter() for case in CASES}
    clean=Counter()
    seen=0
    accepted=0
    for i in (12,13):
        for ix,t,v,g,y,total in read(i):
            seen+=1
            # Only aligned cuts are in the archive. At replay, use zero time skew.
            out=trial(net,t,v,g,'ok')
            clean[out.reason]+=1
            if out.state!='retained':
                continue
            accepted+=1
            j=net.choose(t,v,g).index
            if out.index!=j or not np.isclose(out.stamp,t[j]) or tuple(v[j])!=out.velocity:
                raise ValueError('record lost its provenance')
            for case in CASES:
                bad=trial(net,t,v,g,case)
                if bad.state!='withhold' or bad.index!=-1 or bad.velocity is not None:
                    raise ValueError(f'unexpected selection {case} {i} {ix}')
                fault[case][bad.reason]+=1
    return dict(requests=seen,retained=accepted,withheld=seen-accepted,clean_reasons=dict(clean),
                injections=accepted*len(CASES),accepted_faults=0,by_case=fault)

if __name__=='__main__':
    data=run()
    (ROOT/'run').mkdir(exist_ok=True)
    (ROOT/'run/guard11.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data)
