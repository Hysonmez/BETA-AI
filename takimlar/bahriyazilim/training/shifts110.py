"""All 500 launch offsets in the published continuous clips. No phase selection."""
from pathlib import Path
import argparse, json, csv
import numpy as np
from .replay110 import Team,verify
from .continuous110 import continuous

def one(signal):
    key,ix,t,x=signal
    team=Team()
    acc=[]
    for phase in range(500):
        end=np.arange(200+phase,len(x)-99,500)
        if phase==0:np.testing.assert_array_equal(end,(ix+1)*10)
        team.reset()
        for e in end:
            chosen=None
            for j in range(9):
                z=e+j*10
                history=x[z-200:z]
                g=history[:,:3].astype('d').reshape(20,10,3).mean(1).astype('f')
                event=team.step(g,j,six=history)
                if event['state']=='selected':
                    if chosen is not None:raise RuntimeError('duplicate')
                    chosen=event
                if all(team.decisions):break
            if not all(team.decisions) or chosen is None:raise RuntimeError('incomplete')
            # All selections are final before targets are inspected.
            ends=e+np.arange(2,11)*10
            y=np.sqrt(np.square(x[e+10:e+100,:3].astype('d')).reshape(9,30).sum(1)/10)
            dt=(t[ends-1]-t[ends[0]-1])*1.e-9
            slots=[v['slot'] for v in team.decisions]
            team.finish(y[slots],dt[slots])
            j=chosen['slot']
            acc.append([int(key[-2:]),phase,e,int(e+10*(1+j)),int(chosen['decision']=='oner'),
                        int(chosen['reason']),y[j],dt[j],chosen['watch'],
                        int(((y<=1.5)&(dt<=.9000001)).any()),int(chosen['median']>=3)])
    return np.asarray(acc)

def summarize(rows):
    out={}
    for n in (500,10,1):
        r=rows[rows[:,1]%n==0]
        g=out[str(n)]={'requests':len(r),'reachable':int(r[:,9].sum())}
        for key,idx in (('base',(r[:,4]==1)&(r[:,5]!=7)),('decay',r[:,5]==7),
                        ('combined',r[:,4]==1),('watch',r[:,8]==1)):
            a=r[idx]
            bad=(a[:,6]>1.5)|(a[:,7]>.9000001)
            distinct=lambda x:len(set(map(tuple,x[:,[0,3]])))
            g[key]=dict(count=len(a),errors=int(bad.sum()),unique=distinct(a),
                        unique_errors=distinct(a[bad]))
    return out

def run(out,jobs):
    from concurrent.futures import ProcessPoolExecutor
    lock=verify()
    out.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows=np.concatenate(list(pool.map(one,continuous())))
    report=summarize(rows)
    report['lock']=lock
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    with (out/'offers.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('voyage phase request_end target yes reason rms delay watch reachable high'.split())
        w.writerows(rows[(rows[:,4]+rows[:,8])>0])
    print(report)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args()
    run(a.out,a.jobs)
