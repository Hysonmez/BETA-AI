"""Paired, chronological comparison. No outcome is exposed to the planner before closure."""
from pathlib import Path
import argparse,csv,hashlib,json,platform
import numpy as np
from src.upgrade21 import Team
from .replay20 import ROOT,trial,signals,cases,check,ALL,POHANG
from .study20 import verify as verify20,NEW
from .import_voyage20 import voyages,segments

DOC=ROOT/'docs/v21'
OLD=ROOT/'docs/v20/study/primary/requests.csv'

def old_results():
    with OLD.open() as f:
        return {(r['group'],r['key'],int(r['ix'])):(int(r['slot']),int(r['yes']),int(r['base_slot']))
                for r in csv.DictReader(f)}

def mark(team,group,key,ix,y,t,lead,event,ms):
    picks=team.decisions
    slots=[d['slot'] for d in picks]
    b,u,j=slots[3],slots[4],slots[-1]
    if min(slots)<0 or max(slots)>8 or event['slot']!=j:raise ValueError('wrong targets')
    if len(team.probes)+6!=len(picks):raise ValueError('missing probes')
    eligible=(y[:9]<=1.5)&(t[:9]<=.9000001)
    old=picks[4]['decision']=='oner'
    yes=event['decision']=='oner'
    r=dict(group=group,key=key,ix=int(ix),reachable=int(eligible.any()),
      baseline_slot=b,old_slot=u,old_yes=int(old),old_ok=int(eligible[u]),
      slot=j,yes=int(yes),ok=int(eligible[j]),truth=float(y[j]),delay=float(t[j]),
      lead_ms=float(lead[j]) if lead is not None else 0.,source=event['source21'],
      mean=event['estimate'],upper=event['upper'],closed=team.memory.count,
      n_mild=team.snapshot[0].n,n_rough=team.snapshot[1].n,
      bias_mild=team.snapshot[0].bias,bias_rough=team.snapshot[1].bias,
      first=float(y[0]),passive=float(y[b]),ms=ms)
    errors=[]
    for h in team.probes:
        value=float(y[h.slot])
        if t[h.slot]>.9000001:continue
        z=float(value<=1.5)
        errors.append((h.support,abs(h.mu-value),abs(h.corrected-value),
                       (h.prob-z)**2,(h.score-z)**2))
    team.finish(y[slots],t[slots])
    return r,errors

def compare(group,key,ix,g,y,t,raw,six,team):
    check(ix,g,y,t)
    team.reset()
    for i,index in enumerate(ix):
        if i and key not in POHANG and index-ix[i-1]!=50:team.reset()
        event,ms=trial(team,g[i],None if raw is None else raw[0][i],None if six is None else six[i])
        yield mark(team,group,key,index,y[i],t[i],None if raw is None else raw[1][i],event,ms)

def stream(group,source,team):
    for key,t,x in source:
        if group=='outside':
            if len(t)!=len(x) or not np.all((np.diff(t)>5_000_000)&(np.diff(t)<15_000_000)):
                raise ValueError('external timestamps')
            runs=[(0,len(t))]
        else:runs=segments(t)
        for a,b in runs:
            team.reset()
            for i in range(a,b-299,500):
                h=x[i:i+280]
                g=h[:,:3].astype('d').reshape(28,10,3).mean(1).astype('f')
                event,ms=trial(team,g,None,h)
                start=i+210+10*np.arange(9)
                ys=x[start[:,None]+np.arange(10),:3].astype('d')
                y=np.sqrt(np.square(ys).sum(-1).mean(1))
                dt=(t[start+9]-t[start[0]+9])*1.e-9
                lead=(t[start]-t[start-11])*1.e-6
                yield mark(team,group,key,i,y,dt,lead,event,ms)

def describe(rr,errors):
    z=lambda col:np.array([r[col] for r in rr])
    count=lambda v:int(v.sum())
    y,ok=z('yes')>0,z('ok')>0
    old,old_ok=z('old_yes')>0,z('old_ok')>0
    gains=y&ok&~(old&old_ok)
    losses=old&old_ok&~(y&ok)
    out=dict(n=len(rr),reachable=count(z('reachable')),old_correct=count(old&old_ok),old_wrong=count(old&~old_ok),
        correct=count(y&ok),wrong=count(y&~ok),added=count(gains),lost=count(losses),
        added_wrong=count(y&~ok&~(old&~old_ok)),prevented=count(old&~old_ok&~(y&~ok)),
        late=count(y&(z('delay')>.9000001)),over20=count(y&(z('ms')>20)),
        passive_gain=round(100*(1-float(z('passive').sum()/z('first').sum())),5),
        mild=count(y&(z('source')=='mild')),rough=count(y&(z('source')=='rough')),
        probe_count=len(errors),series=count(z('closed')==0))
    if errors:
        e=np.asarray(errors,dtype=float)
        for name,idx in (('all',e[:,0]>=0),('warmed',e[:,0]>=6)):
            if idx.any():
                out[name]=dict(n=count(idx),**dict(zip(('raw_mae','adapt_mae','raw_brier','adapt_brier'),
                                                        e[idx,1:].mean(0).tolist())))
    return out

def report(root,groups,adapt=True,external=None,cautious=False):
    team=Team(adapt=adapt,cautious=cautious)
    root.mkdir(exist_ok=False,parents=True)
    previous=old_results()
    stats={}
    with (root/'requests.csv').open('w',newline='') as f:
        writer=None
        for name in groups:
            if name=='new':
                gen=stream(name,voyages(NEW),team)
            elif name=='outside':
                if external is None:raise ValueError('missing data')
                gen=stream(name,external(),team)
            else:
                gen=(pair for key,*data in cases(name)
                     for pair in compare(name,key,*data,*signals(name,key,*data),team))
            rows=[]; err=[]
            for row,errors in gen:
                k=(name,row['key'],row['ix'])
                if name!='outside' and previous[k]!=(row['old_slot'],row['old_yes'],row['baseline_slot']):
                    raise ValueError('V2.0 shadow mismatch '+str(k))
                if writer is None:
                    writer=csv.DictWriter(f,list(row),lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row);err.extend(errors)
            stats[name]=d=describe(rows,err)
            print(root.name,name,*[d[q] for q in ('n','old_correct','old_wrong','correct','wrong','added','lost','mild','rough')],flush=True)
    (root/'metrics.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    return stats

def run(out,groups):
    verify20()
    out.mkdir(parents=True,exist_ok=False)
    files=['src/adapt21.py','src/upgrade21.py','training/replay21.py','docs/v21/plan.md']
    meta=dict(machine=platform.machine(),python=platform.python_version(),sources={
        p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files})
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    report(out/'adaptive',groups)
    six=[g for g in groups if g in ('prior','seen','holdout','new')]
    if six:
        report(out/'fixed',six,False)
        report(out/'cautious',six,cautious=True)
        report(out/'cautious_fixed',six,False,cautious=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--groups',nargs='+',default=(*ALL,'new'),choices=(*ALL,'new'))
    args=p.parse_args()
    run(args.out,args.groups)
