"""First qualifying target at full lead. No online calibration or future-driven edits."""
import argparse,csv,json,hashlib,time
from pathlib import Path
import numpy as np
from src.refine110 import ROOT,DOC,Predictor,accept
from .flow_refine110 import DATA,read,all_records,targets,dmdata


def locked():
    for path in [DOC/'locked.sha256',DOC/'context.sha256',DOC/'rounding.sha256']:
        for line in path.read_text().splitlines():
            digest,name=line.split('  ',1)
            f=DOC/'pre-rounding.txt' if path.name=='locked.sha256' and name=='src/refine110.py' else ROOT/name
            if hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
                raise ValueError(name)


def score(p,x,single=False):
    rough=np.sqrt(np.square(x[:,:,:3].astype('d').reshape(-1,20,10,3).mean(2)).sum(2).mean(1))
    costs=[]
    if single:
        rows=[]
        for g in x:
            tic=time.perf_counter_ns()
            a=p.infer(g)
            costs.append((time.perf_counter_ns()-tic)*1e-6)
            rows.append([a['mu'],a['upper'],a['prob']])
        z=np.array(rows)
    else:
        z=np.concatenate([p.engine.run(None,{'raw':g})[0] for g in np.array_split(x,(len(x)+511)//512)])
    z[:,2]=np.clip(z[:,2],0,1)
    return np.column_stack([z,rough]),costs


def gate(z):
    context=json.loads((DOC/'context.json').read_text())['choice']
    policy=json.loads((ROOT/'model/v110/refine/policy.json').read_text())
    a,q,p,r=z.transpose(2,0,1)
    base=accept(a,q,p,policy['p'],policy['bound'])
    return dict(base=base,
        context=base|((r>1.5)&accept(a,q,p,context['p'],context['bound'])),
        fixed=accept(a,q,p,.90,True),explore=accept(a,q,p,.50,False))


def result(z,flag,ix,y,dt,lead):
    i=np.flatnonzero(flag.any(1))
    j=flag[i].argmax(1)
    v=y[i,j]
    bad=v>1.5
    delay=dt[i,j]
    late=delay>.9000001
    opt=(y<=1.5)&(dt<=.9000001)
    ref=y[:,:9]
    r=dict(n=len(z),opp=int(opt.any(1).sum()),reachable=int(opt[:,:9].any(1).sum()),
        yes=len(i),wrong=int(bad.sum()),late=int(late.sum()),correct=int((~late&~bad).sum()),
        mae=float(abs(z[:,:,0]-ref).mean()),brier=float(np.square(z[:,:,2]-(ref<=1.5)).mean()),
        max_p=float(z[:,:,2].max()),max_feasible=float(z[:,:,2][opt[:,:9]].max()) if opt[:,:9].any() else None,
        lead_min_ms=float(lead[i,j].min()) if len(i) else None)
    calls=[dict(origin=int(ix[k]),slot=int(s),target=int(ix[k]+2+s),mu=z[k,s,0],upper=z[k,s,1],
           prob=z[k,s,2],rms_history=z[k,s,3],actual=y[k,s],wait_ms=dt[k,s]*1.e3,lead_ms=lead[k,s],
           wrong=int(y[k,s]>1.5),late=int(dt[k,s]>.9000001)) for k,s in zip(i,j)]
    return r,calls


def write(path,items):
    if not items:
        return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0])
        w.writeheader()
        w.writerows(items)


def main(dest):
    locked()
    p=Predictor()
    groups={}
    elapsed=[]
    scores={}
    calls=[]
    for key,m in json.loads((DATA/'manifest.json').read_text()).items():
        ix,x,y,dt,lead=read(key)
        stack=np.stack([x[:,10*j:10*j+200] for j in range(9)],axis=1)
        vals,costs=score(p,stack.reshape(-1,200,6),True)
        elapsed.extend(costs)
        z=vals.reshape(len(ix),9,4)
        scores[key]=z
        groups.setdefault(m['group'],[]).append((z,ix,y,dt,lead))
        for method,b in gate(z).items():
            _,a=result(z,b,ix,y,dt,lead)
            calls.extend([dict(group=m['group'],key=key,method=method,**r) for r in a])
    summary={}
    for group,items in groups.items():
        z,ix,y,dt,lead=[np.concatenate(parts) for parts in zip(*items)]
        for method,b in gate(z).items():
            stat,_=result(z,b,ix,y,dt,lead)
            summary[group+'.'+method]=stat
            print(group,method,stat['n'],stat['correct'],stat['wrong'],stat['late'],
                round(stat['max_p'],5),round(stat['max_feasible'],5),flush=True)
    meta=dict(summary=summary,latency_ms=dict(zip(['p50','p95','max'],np.percentile(elapsed,[50,95,100]))))
    dest.mkdir(exist_ok=False,parents=True)
    (dest/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(dest/'trace.npz',**scores)
    write(dest/'calls.csv',calls)


def phases(dm,waves,dest):
    locked()
    p=Predictor()
    rows=[]
    hits=[]
    unique={}
    def stream():
        for group,key,h,t,ix,_ in all_records(dm,waves):
            yield group,key,h,t,ix
        for sensor in (2,3):
            for i in range(1,6):
                h,t,ix,_=dmdata(dm,i,sensor)
                yield f'prior-imu{sensor}',f'DMIAN-{i:02d}',h,t,ix
    for group,key,h,t,ix in stream():
        end=(ix[:,None]+np.arange(1,10))*10
        steps,ind=np.unique(end,return_inverse=True)
        parts=[]
        for chunk in np.array_split(steps,(len(steps)+511)//512):
            parts.append(score(p,h[chunk[:,None]+np.arange(-200,0)].astype('f'))[0])
        z=np.concatenate(parts)[ind.reshape(end.shape)]
        y,dt,lead=targets(h,t,ix)
        phase=(ix-19)%50
        for method,flags in gate(z).items():
            unique.setdefault(group+'.'+method,{})
            for offset in range(50):
                mask=phase==offset
                if not mask.any():
                    continue
                values,calls=result(z[mask],flags[mask],ix[mask],y[mask],dt[mask],lead[mask])
                rows.append(dict(group=group,key=key,phase=offset,method=method,**values))
                for r in calls:
                    if group.startswith('prior'):
                        hits.append(dict(group=group,key=key,phase=offset,method=method,**r))
                    unique.setdefault(group+'.'+method,{})[(key,r['target'])]=r['wrong']
    totals={}
    for tag,t in unique.items():
        group,method=tag.split('.')
        part=[a for a in rows if a['group']==group and a['method']==method]
        totals[tag]=dict(distinct=len(t),distinct_wrong=sum(t.values()),
            **{k:sum(a[k] for a in part) for k in ('n','yes','correct','wrong','late')})
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'summary.json').write_text(json.dumps(totals,indent=2,allow_nan=False)+'\n')
    write(dest/'groups.csv',rows)
    write(dest/'prior.csv',hits)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--phase',nargs=2,type=Path)
    a=parser.parse_args()
    if a.phase:
        phases(*a.phase,a.out)
    else:
        main(a.out)
