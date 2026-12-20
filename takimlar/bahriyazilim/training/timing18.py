"""Measure release and cleanup separately on identical sequences with paired order."""
from pathlib import Path
import argparse,json,csv,time
import numpy as np
from src.ensemble18 import Team
from src.paced18 import Scheduled
from .replay18 import cases, POHANG, verify

# Fixed chronological prefixes, no label-based subsampling.
SETS=(('legacy','suffix-20-18-07',80),('external','zenodo18390431',100),
      ('prior','DMIAN-02',49),('novel','valkyrie',100),('canoe17','tail-20-18-07',80))


def stepper(team,g):
    peak=cpu=0.
    selected=None
    for j in range(27):
        # No features after the first nine slots can enter a forecast.
        start=time.perf_counter_ns()
        row=team.step(g[j:j+20] if j<=8 else None,j)
        ms=(time.perf_counter_ns()-start)*1.e-6
        peak=max(peak,ms)
        cpu+=ms
        if row['state']=='selected':
            if selected is not None:raise ValueError('two releases')
            selected=(row['decision']=='oner',j,ms,cpu)
        if all(team.decisions):break
    if selected is None or not all(team.decisions):
        raise RuntimeError('incomplete')
    return (*selected,peak,cpu,j)


def paired(out):
    out.mkdir(parents=True,exist_ok=False)
    lock=verify()
    teams=[Team(),Scheduled()]
    log=[]
    for group,key,size in SETS:
        ix,g,y,t=next(d[1:] for d in cases(group) if d[0]==key)
        if len(ix)<size:raise ValueError('size')
        for team in teams:team.reset()
        for i,index in enumerate(ix[:size]):
            if i and key not in POHANG and index-ix[i-1]!=50:
                for team in teams:team.reset()
            row=dict(group=group,key=key,ix=int(index))
            captured={}
            for m in (i%2,1-i%2):
                team=teams[m]
                r=stepper(team,g[i])
                captured[m]=(r[:2],team.route['model'],[a['slot'] for a in team.decisions],
                             [a['decision'] for a in team.decisions],team.veto)
                prefix=['joint','paced'][m]
                for name,x in zip(['release','to_choice','peak','total','last_slot'],r[2:]):
                    row[prefix+'_'+name]=x
            if captured[0]!=captured[1]:
                raise ValueError('schedule changed decision')
            (yes,slot),model,slots,_,veto=captured[0]
            for team in teams:team.finish(y[i,slots],t[i,slots])
            row.update(model=model,yes=int(yes),slot=slot,veto=int(veto),actual=float(y[i,slot]))
            log.append(row)
        print('paired',group,size,flush=True)
    with (out/'timing.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(log[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(log)
    summary=dict(lock=lock,n=len(log),yes=sum(r['yes'] for r in log))
    for mode in ('joint','paced'):
        result={}
        for key in ('release','peak','total','to_choice','last_slot'):
            a=np.array([r[mode+'_'+key] for r in log])
            result[key]=dict(zip(['median','p95','max'],np.percentile(a,[50,95,100])))
        result.update(slow=sum(r[mode+'_release']>20 for r in log),
                      slow_yes=sum(r['yes'] and r[mode+'_release']>20 for r in log))
        summary[mode]=result
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    paired(p.parse_args().out)
