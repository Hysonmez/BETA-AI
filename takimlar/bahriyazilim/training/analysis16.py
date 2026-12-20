"""Predeclared controls plus paired diagnostics. No fitting on test outcomes."""
from dataclasses import replace
from pathlib import Path
from collections import defaultdict
import argparse,math,json,csv
import numpy as np
from src.stop16 import Settings,Vessel,Network,SEEDS,CONFIG,ROOT,LIMIT
from src.predict09 import Forecast
from src.mission10 import VesselMargin,motion_scale
from src.final08 import POHANG
from .replay16 import ALL,DEADLINE,describe,streams
from .choose16 import picks,fitting
from .eval14 import check

DOC=ROOT/'docs/v16'
MODELS=('gru','gru8','frequency','linear','last','speed','rank','stop-only','fixed','cap9','seed1601','seed1602','seed1603','v16')
REF=json.loads((ROOT/'model/choice09.json').read_text())

def batch(key,ix,g,y,t,models,forecast,cfgs):
    n=len(ix)
    check(ix,g,y,t)
    # Precomputing all individual decision points is for speed. The decision
    # at j can only see (j:j+20), and the first positive decision always wins.
    views=g[:,np.arange(10)[:,None]+np.arange(20)]
    score={k:[] for k in ['gru','frequency','linear']}
    for j in range(10):
        p,_=forecast(views[:,j])
        for k in score:score[k].append(p[k])
    score={k:np.stack(v,axis=1) for k,v in score.items()}
    score['last']=np.repeat(np.linalg.norm(g[:,19:29],axis=2)[:,:,None],10,axis=2)
    outputs={}
    for seed,model in models.items():
        outputs[seed]=np.stack([model.infer(views[:,j]) for j in range(10)],1)
    support=np.sqrt((g[:,:20].astype('d')**2).sum(2).mean(1))
    possible=((y<=LIMIT)&(t<=DEADLINE)).any(1)
    reset=np.r_[True,np.diff(ix)!=50] if key not in POHANG else np.arange(n)==0
    results={}
    for tag in MODELS:
        old=tag not in cfgs
        if old:
            z=score['gru' if tag=='gru8' else tag]
            cap=8 if tag=='gru8' else 9
            slot=np.argmax(np.stack([z[:,j,0]<=z[:,j,:cap-j+1].min(1) for j in range(cap+1)],1),1)
        else:
            cfg=cfgs[tag]
            z=outputs[cfg.seed]
            slot=picks(cfg,z)
        rows=np.empty((n,11),dtype='d')
        for i,j in enumerate(slot):
            if reset[i]:c=VesselMargin(REF) if old else Vessel(cfg)
            mu=float(z[i,j,0])
            if old:
                c.pending_scale=motion_scale(g[i,j:j+20])
                up=c.upper(mu)
            else:
                up,s,q=c.inspect(z[i,j])
                c.commit(mu,s)
            obs=y[i,j]
            c.observe(mu,float(obs))
            rows[i]=[ix[i],j,up<=LIMIT,mu,up,y[i,0],obs,t[i,j],possible[i],0.,support[i]]
        results[tag]=rows
    return results

def controls():
    records=json.loads(CONFIG.read_text())
    main=Settings.load()
    cfg={'v16':main,'cap9':replace(main,cap=9),'fixed':replace(main,adaptive=False)}
    for m in ('speed','rank','stop'):
        cfg['stop-only' if m=='stop' else m]=Settings(**records['trials'][f'{m}-{main.seed}']['settings'])
    for seed in SEEDS:
        cfg[f'seed{seed}']=Settings(**records['trials'][f'blend-{seed}']['settings'])
    return cfg

def data():
    cfg=controls()
    nets={k:Network(k) for k in SEEDS}
    forecast=Forecast(['gru','frequency','linear'])
    allrows={}
    for group in ('dev',)+ALL:
        for key,ix,g,y,t in (fitting('dev') if group=='dev' else streams(group)):
            table=batch(key,ix,g,y,t,nets,forecast,cfg)
            for name,x in table.items():allrows[group,key,name]=x
        print(group,'complete',flush=True)
    return allrows

def quota(allrows):
    # Replicate the V1.4 dev-only floor of 195 subject to the original
    # threshold. Include V1.6 at the same target or the smaller feasible count.
    col={}
    for m in ('gru','frequency','last','linear','v16'):
        col[m]=np.sort(np.concatenate([x[:,4] for (g,k,mode),x in allrows.items() if g=='dev' and mode==m]))
    count=min(int(sum(v<=LIMIT)) for v in col.values())
    return count,{k:float(v[count-1]) for k,v in col.items()}

def selected(r,policy,cut):
    x=r.copy()
    if policy=='common':
        x=x[x[:,10]<=LIMIT]
        x[:,2]=1
    elif policy=='quota':x[:,2]=x[:,4]<=cut
    return x

def stats(x):
    d=describe(x[:,:10])
    # The common-support diagnostic accepts every retained choice. Count only
    # actual abstentions under high_mu, never a simultaneously accepted row.
    d['high_mu']=int(np.sum((x[:,2]==0)&(x[:,6]<=LIMIT)&(x[:,7]<=DEADLINE)&(x[:,3]>LIMIT)))
    if d['correct']+d['high_mu']+d['margin']+d['missed_slot']!=d['opportunities']:
        raise AssertionError('each opportunity must have one outcome')
    for k in ('p50_ms','p95_ms','max_ms'):d.pop(k)
    d['precision']=100*d['correct']/d['yes'] if d['yes'] else None
    d['recall']=100*d['correct']/d['opportunities'] if d['opportunities'] else None
    d['within']=d['yes']-d['wrong']
    return d

def interval(rivals,base):
    def sums(rows):
        out=defaultdict(lambda:np.zeros(6))
        for key,v in rows.items():
            if not len(v):continue
            yes=v[:,2]>0
            hit=yes&(v[:,6]<=LIMIT)&(v[:,7]<=DEADLINE)
            out[key.removeprefix('suffix-')]+=[len(v),v[:,5].sum(),v[:,6].sum(),hit.sum(),
                                              sum(yes&(v[:,6]>LIMIT)),v[:,7].sum()]
        return out
    a,b=sums(rivals),sums(base)
    assert a.keys()==b.keys()
    keys=sorted(a)
    if len(keys)<2:return None
    a,b=[np.stack([d[k] for k in keys]) for d in (a,b)]
    np.testing.assert_array_equal(a[:,:2],b[:,:2])
    sample=np.random.default_rng(1616).integers(len(a),size=(5000,len(a)))
    delta=(a-b)[sample].sum(1)
    n=b[sample].sum(1)
    ret={'sources':len(a)}
    for k,v in [('gain_pp',100*delta[:,2]/n[:,1]),('hits100',-100*delta[:,3]/n[:,0]),
                ('wrong100',-100*delta[:,4]/n[:,0]),('wait_ms',-1000*delta[:,5]/n[:,0])]:
        ret[k+'_lo'],ret[k+'_hi']=np.percentile(v,[2.5,97.5]).tolist()
    return ret

def gates(rows):
    table={(r['group'],r['mode']):r for r in rows if r['protocol']=='normal'}
    tests=[]
    for group in ALL:
        a,b=table[group,'gru'],table[group,'v16']
        tests.extend([dict(group=group,test=k,baseline=a[k],candidate=b[k],passed=b[k]<=a[k]) for k in ('wrong','late')])
        if group in ('legacy','fresh','holdout'):
            tests.append(dict(group=group,test='gain',baseline=a['gain'],candidate=b['gain'],passed=b['gain']>=a['gain']-.5))
        if group=='prior':
            tests.append(dict(group=group,test='early',baseline=0,candidate=b['correct'],passed=b['correct']>=1))
    a,b=(sum(table[group,tag]['correct'] for group in ALL[:5]) for tag in ('gru','v16'))
    tests.append(dict(group='original5',test='hits',baseline=a,candidate=b,passed=b>=a))
    return {'passed':all(v['passed'] for v in tests),'conditions':tests}

def export(allrows,folder,reference=None):
    folder.mkdir(exist_ok=True,parents=True)
    count,limits=quota(allrows)
    full=[]
    singles=[]
    intervals=[]
    signatures={}
    for group in ('dev',)+ALL:
        for protocol in ('normal','common','quota'):
            tables={}
            for mode in MODELS:
                if protocol=='quota' and mode not in limits:continue
                rs={k:selected(r,protocol,limits.get(mode)) for (g,k,m),r in allrows.items() if g==group and m==mode}
                x=np.concatenate(list(rs.values()))
                if not len(x):continue
                tables[mode]=rs
                full.append(dict(protocol=protocol,group=group,mode=mode,**stats(x)))
                if protocol=='normal':
                    for key,xx in rs.items():
                        singles.append(dict(group=group,key=key,mode=mode,**stats(xx)))
                        if group!='dev' and mode in ('gru','v16'):
                            k=f'{"stop" if mode=="v16" else mode}.{group}.{key}'
                            if reference is not None:
                                np.testing.assert_array_equal(reference[k][:,:3],xx[:,:3],err_msg=k)
                            signatures[k]=xx[:,:3].astype(np.int64)
            if group!='dev' and tables:
                for tag,rs in tables.items():
                    if tag=='v16':continue
                    v=interval(rs,tables['v16'])
                    if v:intervals.append(dict(group=group,protocol=protocol,rival=tag,**v))
    for f,rows in [('groups',full),('voyages',singles),('paired',intervals)]:
        with (folder/(f+'.csv')).open('w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    gate=gates(full)
    (folder/'decision.json').write_text(json.dumps(dict(dev_count=count,limits=limits,gate=gate),indent=2,allow_nan=False)+'\n')
    np.savez_compressed(folder/'choices.npz',**signatures)
    print('quota',count,'failed',[(r['group'],r['test']) for r in gate['conditions'] if not r['passed']])
    return full

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('out',type=Path)
    a.add_argument('--reference',type=Path)
    arg=a.parse_args()
    ref=None if arg.reference is None else np.load(arg.reference,allow_pickle=False)
    export(data(),arg.out,ref)
