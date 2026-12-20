"""Same-epoch comparison. Wave is diagnostic only; it saw rough segments."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json
import numpy as np

from src.refine110 import ROOT,DOC,Predictor
from src.wave17 import Network
from src.hf19 import Predictor as Short
from .replay_refine110 import locked,gate,score
from .flow_refine110 import read,DATA,all_records,targets


def inputs(dm,follow):
    from .fit_refine110 import segments
    from .fit_high17 import source
    for group,key,h in segments(dm,follow,'cal'):
        if group=='rough':
            _,whole=source(dm,int(key.split('-')[0]),1)
            h=whole[int(len(whole)*.80):]
        yield group,key,h


def evaluate(models,h,end):
    six,short,wave=models
    blocks=[]
    for k in np.array_split(end,(len(end)+383)//384):
        x=h[k[:,None]+np.arange(-200,0)].astype('f')
        z=score(six,x)[0]
        b=short.batch(x[:,-80:,:3])
        g=x[:,:,:3].astype('d').reshape(len(k),20,10,3).mean(2)
        w=wave.infer(g)[:,0]
        blocks.append(np.column_stack([z,b['mu'],b['upper'],b['prob'],w]))
    return np.concatenate(blocks)


def mask(z,p):
    m,q,b,r,h,u,a,w=z.T
    stand=gate(z[:,None,:4])['base'].ravel()
    six=(m<=1.50)&(b>=.50)
    short=(h<=1.50)&(a>=.50)
    v=w<=1.50
    both=six&short
    extra=(r>1.5)&both&((b+a)*.5>=p)
    return dict(wave=v,short=short,six=six,wave_short=v&short,both=both,watch=both&v,
                base=stand,addition=extra,paired=stand|extra)


def measures(yes,y):
    grid=np.lib.stride_tricks.sliding_window_view(yes,9)
    pos=np.flatnonzero(grid.any(1))
    hit=pos+grid[pos].argmax(1)
    bad=y>1.5
    # Each raw epoch appears in one or more overlapping windows. Count once too.
    return dict(n=len(grid),yes=len(hit),wrong=int(bad[hit].sum()),
                distinct=int(yes.sum()),errors=int((yes&bad).sum()),
                picked=len(np.unique(hit)),picked_bad=int(bad[np.unique(hit)].sum()))


def totals(records,p,all_methods=True):
    out={}
    for group,key,z,y in records:
        for mode,b in mask(z,p).items():
            if not all_methods and mode!='paired':
                continue
            row=measures(b,y)
            for part in (group,'all'):
                item=out.setdefault(mode,{}).setdefault(part,dict.fromkeys(row,0))
                for k,v in row.items():
                    item[k]+=v
    return out


def policy(dm,follow,dest):
    locked()
    models=Predictor(),Short(),Network()
    records=[]
    for g,key,h in inputs(dm,follow):
        end=np.arange(200,len(h)-19,10)
        z=evaluate(models,h,end)
        y=np.sqrt(np.square(h[end[:,None]+np.arange(10,20),:3].astype('d')).sum(-1).mean(1))
        records.append((g,key,z,y))
    trials=[]
    for p in np.arange(50,100)/100:
        a=totals(records,p,False)['paired']
        valid=(a['rough']['picked']>=5 and all(a[k]['wrong']<=q*a[k]['yes']
              for k,q in zip(('all','rough','mild','canoe'),(.03,.10,.05,.05))))
        trials.append(dict(p=float(p),valid=valid,**a))
    def order(t):
        r,a=t['rough'],t['all']
        return r['picked']-r['picked_bad'],a['yes']-a['wrong'],-a['wrong'],t['p']
    best=max([t for t in trials if t['valid']],key=order,default=dict(p=2.,valid=False))
    p=best['p']
    table=totals(records,p)
    dest.mkdir(parents=True,exist_ok=False)
    meta=dict(choice=best,summary=table,trials=trials)
    (dest/'policy.json').write_text(json.dumps(meta,indent=2)+'\n')
    with gzip.open(dest/'cal.csv.gz','wt',newline='') as f:
        c=csv.writer(f)
        c.writerow(['group','key','end_exclusive','mu','upper','prob','rms_history','hf_mu','hf_upper',
                    'hf_prob','wave_mu','actual',*table])
        for g,key,z,y in records:
            votes=np.column_stack(list(mask(z,p).values())).astype(int)
            c.writerows([g,key,200+10*i,*v,y[i],*votes[i]] for i,v in enumerate(z))
    files=[dest/'policy.json',dest/'cal.csv.gz',DOC/'agreement-plan.md',ROOT/'training/agreement_refine110.py']
    (dest/'agreement.sha256').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in files))
    print('p',p)
    for k,v in table.items():
        print(k,v['rough'],v['mild'])


def test(dest,reference):
    locked()
    models=Predictor(),Short(),Network()
    p=json.loads((reference/'policy.json').read_text())['choice']['p']
    stats={}
    for key,entry in json.loads((DATA/'manifest.json').read_text()).items():
        ix,x,y,dt,lead=read(key)
        group=entry['group']
        ends=(np.arange(len(ix))[:,None]*280+200+np.arange(9)*10).ravel()
        z=evaluate(models,x.reshape(-1,6),ends)
        for method,yes in mask(z,p).items():
            yes=yes.reshape(-1,9)
            i=np.flatnonzero(yes.any(1))
            j=yes[i].argmax(1)
            r=stats.setdefault(group+'.'+method,dict(n=0,correct=0,wrong=0,late=0))
            r['n']+=len(ix)
            r['correct']+=int(((y[i,j]<=1.5)&(dt[i,j]<=.9000001)).sum())
            r['wrong']+=int((y[i,j]>1.5).sum())
            r['late']+=int((dt[i,j]>.9000001).sum())
    (dest/'replay.json').write_text(json.dumps(stats,indent=2)+'\n')
    print({k:v for k,v in stats.items() if k.endswith(('.watch','.paired','.addition'))})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest',type=Path)
    p.add_argument('--fit',nargs=2,type=Path)
    p.add_argument('--ref',type=Path,default=DOC/'agreement')
    a=p.parse_args()
    if a.fit:
        policy(*a.fit,a.dest)
    else:
        test(a.dest,a.ref)
