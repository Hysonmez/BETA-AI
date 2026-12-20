"""Repeat the original 500-offset diagnostic, never treat overlapping rows as independent."""
import argparse,csv,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .continuous110 import continuous
from .replay20 import trial,verify,FOLDER
from src.upgrade21 import Team

def one(a):
    (key,ix,t,x),model,step,profile=a
    team=Team(cautious=profile=='cautious',adapt=profile!='fixed')
    rows=[]
    for phase in range(0,500,step):
        team.reset()
        q=np.arange(200+phase,len(x)-99,500)
        if not phase:np.testing.assert_array_equal(q,(ix+1)*10)
        for e in q:
            h=x[e-200:e+80]
            g=h[:,:3].astype('d').reshape(28,10,3).mean(1).astype('f')
            event,_=trial(team,g,None,h)
            starts=e+np.arange(1,10)*10
            y=np.sqrt(np.square(x[e+10:e+100,:3].astype('d')).reshape(9,30).sum(1)/10)
            dt=(t[starts+9]-t[starts[0]+9])*1.e-9
            picks=[v['slot'] for v in team.decisions]
            b,j=picks[4],picks[-1]
            old=team.decisions[4]['decision']=='oner'
            team.finish(y[picks],dt[picks])
            ok=(y<=1.5)&(dt<=.9000001)
            rows.append((int(key[-2:]),phase,e,starts[b],int(old),int(ok[b]),starts[j],
                int(event['decision']=='oner'),int(ok[j]),int(ok.any())))
    return np.array(rows)

def summarize(a):
    s=dict(n=len(a),reachable=int(a[:,9].sum()))
    for name,i in [('v20',3),('v21',6)]:
        r=a[a[:,i+1]==1]
        bad=r[r[:,i+2]==0]
        distinct=lambda z:len(set(zip(z[:,0],z[:,i])))
        s[name]=dict(correct=len(r)-len(bad),wrong=len(bad),distinct=distinct(r),distinct_wrong=distinct(bad))
    return s

def run(out,model,jobs,step,profile='balanced'):
    verify()
    out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        rows=np.concatenate(list(ex.map(one,[(a,model,step,profile) for a in continuous()])))
    report={str(n):summarize(rows[rows[:,1]%n==0]) for n in sorted(set([500,10,step]),reverse=True) if n%step==0}
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'offers.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('voyage phase end base_target base_yes base_ok target yes ok reachable'.split())
        w.writerows(rows[(rows[:,4]+rows[:,7])>0])
    print(report)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--step',type=int,choices=(1,10,500),default=1)
    p.add_argument('--profile',choices=['balanced','cautious','fixed'],default='balanced')
    a=p.parse_args()
    run(a.out,FOLDER,a.jobs,a.step,a.profile)
