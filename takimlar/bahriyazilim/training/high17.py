"""Full lead, six-axis diagnostic. Inputs for the decision stop ten samples before target."""
from pathlib import Path
import csv,json,time,hashlib,argparse
import numpy as np
from src.high17 import DOC,models,infer,ROOT
from .confirm17 import load,DATA
from .replay16 import DEADLINE

def evaluate_batch(nets,x):
    return np.stack([infer(nets,x[:,10*j:10*j+80]) for j in range(9)],1)

def accept(z,threshold):
    if threshold is None:return (z[...,1]<=1.5)&(z[...,2]>=.9)
    return (z[...,0]<=1.5)&(z[...,2]>=threshold)

def choose_assets(folder):
    from .fit_high17 import subset
    nets=models()
    histories=[]
    for i in range(6,12):
        (x,)=subset(folder,i,True)
        ends=np.arange(80,len(x)-99,10)
        obs=x[ends[:,None]+np.arange(-80,80)]
        targets=x[ends[:,None,None]+np.arange(10,100,10)[None,:,None]+np.arange(10),:3]
        y=np.sqrt(np.square(targets).sum(3).mean(2))
        histories.append((i,evaluate_batch(nets,obs),y))
    grid=[]
    for th in [None]+[k/100 for k in range(50,100)]:
        tot=bad=nt=nb=0
        for i,z,y in histories:
            flag=accept(z,th)
            ix=np.flatnonzero(flag.any(1))
            values=y[ix,flag.argmax(1)[ix]]
            tot+=len(ix)
            bad+=int((values>1.5).sum())
            if i<10:
                nt+=len(ix)
                nb+=int((values>1.5).sum())
        ok=tot>=30 and bad<=.03*tot and nt>=5 and nb<=.05*nt
        grid.append(dict(threshold=th,total=tot,bad=bad,rough=nt,rough_bad=nb,valid=ok))
    valid=[r for r in grid[1:] if r['valid']]
    choice=max(valid,key=lambda d:(d['total'],-d['bad'])) if valid else grid[0]
    print('dev',grid[0],choice)
    (DOC/'choice.json').write_text(json.dumps(dict(choice=choice,grid=grid),indent=2)+'\n')

def run(dest,batch=False):
    dest.mkdir(parents=True,exist_ok=False)
    nets=models()
    th=json.loads((DOC/'choice.json').read_text())['choice']['threshold']
    # Prospect is retrospective and may only prepare a reversible operation.
    # It does not enter either full-lead recommendation count.
    methods={'fixed':None,'cal':th,'prospect':.5}
    rows=[]
    elapsed=[]
    for source in json.loads((DATA/'manifest.json').read_text()):
        x,ns,start,y,dt,ix=load(source)
        if batch:z=evaluate_batch(nets,x)
        for i,index in enumerate(ix):
            chosen={}
            for j in range(9):
                if batch:score=z[i,j]
                else:
                    st=time.perf_counter_ns()
                    score=infer(nets,x[i:i+1,j*10:j*10+80])[0]
                    elapsed.append((time.perf_counter_ns()-st)*1.e-6)
                for method,cutoff in methods.items():
                    if method not in chosen and accept(score,cutoff):chosen[method]=(j,score)
                if len(chosen)==len(methods):break
            # No labels, timestamps, or subsequent windows are involved in the decisions above.
            for name in methods:
                row=dict(group=source['group'],key=source['key'],index=int(index),policy=name,
                         slot=-1,correct=0,wrong=0,late=0,mu=None,upper=None,p=None,value=None,lead_ms=None)
                if name in chosen:
                    slot,(mu,up,p)=chosen[name]
                    value=float(y[i,slot])
                    late=dt[i,slot]>DEADLINE
                    row.update(slot=slot,mu=mu,upper=up,p=p,value=value,wrong=int(value>1.5),
                        late=int(late),correct=int(not late and value<=1.5),
                        lead_ms=float(start[i,slot]-ns[i,79+10*slot])*1.e-6)
                rows.append(row)
    with (dest/'trace.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    stats={}
    for group in ('prior','seen','canoe'):
        for name in methods:
            part=[r for r in rows if r['group']==group and r['policy']==name]
            tot=dict(n=len(part),yes=sum(r['slot']>=0 for r in part),**{k:sum(r[k] for r in part) for k in ['correct','wrong','late']})
            stats[group+'.'+name]=tot
            print(group,name,tot,flush=True)
    if not batch:stats['compute_ms']=dict(zip(['p50','p95','max'],np.percentile(elapsed,[50,95,100])))
    (dest/'summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cal',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--batch',action='store_true')
    args=p.parse_args()
    if args.cal:choose_assets(args.cal)
    if args.out:run(args.out,args.batch)
