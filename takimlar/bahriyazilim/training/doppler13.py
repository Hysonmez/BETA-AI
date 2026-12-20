"""Secondary archive task. All features are from one completed sensor buffer."""
import csv
import json
import numpy as np
from src.quality11 import ROOT,Scorer,features,transform
from .audit11 import recompute
from .score11 import read,choices
from .ranking13 import SEEDS,split,restrict

DATA=ROOT/'docs/denetim13'
GATES=(0.,.025,.05,.10,.20)

def baselines(v,g):
    speed=np.linalg.norm(v[:,:2],axis=1)
    d=abs(speed-np.median(speed))
    keep=d<=3*np.median(d)
    return dict(robust=int(np.argmin(np.where(keep,speed,np.inf))),
                lever=int(np.argmin(speed+.5*np.deg2rad(g))))

def predict(weights,z,name):
    x=restrict(z,name=='no_xy')
    for layer in (0,2,4):
        w=weights[name+str(layer)]
        x=x@w.transpose(0,2,1)+weights[name+str(layer+1)][:,None,:]
        if layer!=4:
            x=np.maximum(0,x)
    if not np.isfinite(x).all():
        raise ValueError('non-finite output')
    return x[:,:,0]

def switches(score,slow):
    best=int(np.argmin(score))
    gap=score[slow]-score[best]
    return {f'gate{k:g}':(best if gap>k else slow) for k in GATES}

def evaluate(ids,net=None):
    records=[]
    for i in ids:
        if net is None:
            with np.load(ROOT/f'docs/juri/folds11/fold-{i}.npz') as p:
                prior=dict(p)
            with np.load(DATA/f'weights/rank-{i}.npz') as p:
                weights=dict(p)
            if (list(weights['train'])!=split(i) or list(weights['seeds'])!=list(SEEDS)
                    or list(prior['train'])!=split(i)):
                raise ValueError('wrong held-out fold')
            np.testing.assert_allclose(weights['scale'],prior['scale'],rtol=1e-5)
        with np.load(ROOT/f'data/replay13/ref-{i}.npz') as pack:
            refs=pack['metrics']
        pos=0
        for ix,t,v,g,y,_ in read(i):
            speed=np.linalg.norm(v[:,:2],axis=1)
            med=np.median(speed)
            if net is None:
                idx=dict(first=0,last=len(t)-1,quiet=int(g.argmin()),slow=int(speed.argmin()),
                         median=int(np.linalg.norm(v[:,:2]-np.median(v[:,:2],axis=0),axis=1).argmin()),
                         **recompute(prior,v,g))
                z=transform(features(v,g),weights['scale'])
                for name in ('rank','no_xy'):
                    scores=predict(weights,z,name)
                    for seed,score in zip(SEEDS,scores):
                        idx[name+str(seed)]=int(score.argmin())
                    avg=scores.mean(0)
                    idx[name]=int(avg.argmin())
                    if name=='rank':
                        idx.update(switches(avg,idx['slow']))
                high=bool(med>prior['cut'])
            else:
                idx,_=choices(t,v,g,net)
                high=None
            idx.update(baselines(v,g))
            # References and the oracle become accessible only after all choices.
            ref,dt,final=refs[pos:pos+len(t)].T
            pos+=len(t)
            if (y<0).any():
                continue
            idx['oracle']=int(y.argmin())
            errors={k:float(y[j]) for k,j in idx.items()}
            errors['uniform']=float(y.mean())
            avg_ref=float(ref.mean())
            records.append(dict(trip=i,request=ix,choices=idx,errors=errors,n=len(t),high=high,
                 spread=float(np.ptp(speed)),speed=float(med),gyro=float(np.median(g)),dt=float(np.median(dt)),
                 bias={k:float(speed[j]-avg_ref) for k,j in idx.items()},
                 age={k:float(900-1000*t[j]) for k,j in idx.items()},
                 relative={k:e/max(.05,avg_ref) for k,e in errors.items()},
                 end={k:float(final[j]) for k,j in idx.items()} if (final>=0).all() else None))
        if pos!=len(refs):
            raise ValueError('unpaired references')
    return records

def metrics(rows,detail=False):
    if not rows:
        return dict(n=0)
    methods=list(rows[0]['errors'])
    trip=np.array([r['trip'] for r in rows])
    unique=np.unique(trip)
    slow=np.array([r['errors']['slow'] for r in rows])
    summary={}
    # Whole-voyage resampling of paired mean errors. Descriptive only.
    if detail:
        sample=np.random.default_rng(1300).integers(len(unique),size=(10000,len(unique)))
    for k in methods:
        a=np.array([r['errors'][k] for r in rows])
        means=np.array([[slow[trip==i].mean(),a[trip==i].mean()] for i in unique])
        result=dict(mean=float(a.mean()),gain=float(100*(1-a.mean()/slow.mean())),
                    p95=float(np.percentile(a,95)) if k!='uniform' else None,
                    wins=int(sum(a<slow)),losses=int(sum(a>slow)),trips_won=int(sum(means[:,0]>means[:,1])),
                    macro=float(100*(1-means[:,1].mean()/means[:,0].mean())))
        if detail:
            b=means[sample].mean(1)
            result['macro_interval']=np.percentile(100*(1-b[:,1]/b[:,0]),[2.5,97.5]).tolist()
        if k!='uniform':
            result['same']=sum(r['choices'][k]==r['choices']['slow'] for r in rows)
            for field in ('bias','age','relative','end'):
                v=[r[field][k] for r in rows if r[field] is not None]
                result[field]=float(np.mean(v)) if v else None
        summary[k]=result
    return dict(n=len(rows),end_n=sum(r['end'] is not None for r in rows),
                medians={k:float(np.median([r[k] for r in rows])) for k in ('speed','spread','n','gyro','dt')},
                methods=summary)

def age_bins(rows):
    result={}
    for k in ('slow','neural'):
        result[k]=[]
        for start in (0,300,600):
            seq=[r for r in rows if start<=r['age'][k]<start+300+(start==600)]
            result[k].append(dict(from_ms=start,n=len(seq),
                mean=float(np.mean([r['errors'][k] for r in seq])) if seq else None))
    return result

def run(out):
    out.mkdir(exist_ok=True,parents=True)
    dev=evaluate(range(1,12))
    if len(dev)!=629:
        raise ValueError('lost development examples')
    from .nested13 import nested
    result=dict(nested=nested(dev),oof=metrics(dev,True),trips={i:metrics([r for r in dev if r['trip']==i]) for i in range(1,12)},
                low=metrics([r for r in dev if not r['high']]),high=metrics([r for r in dev if r['high']]),
                flat=metrics([r for r in dev if r['spread']<=.05]),age_dev=age_bins(dev))
    net=Scorer()
    result['fixed_dev']=metrics(evaluate((10,11),net))
    seen=evaluate((12,13),net)
    if len(seen)!=182:
        raise ValueError('lost control examples')
    result.update(seen=metrics(seen),age_seen=age_bins(seen))
    by_trip=result['nested']['chosen']
    with (out/'doppler.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['split','trip','request','packets','spread','slow','neural','error_slow','error_neural','age_slow_ms','age_neural_ms','rank','error_rank','nested','error_nested'])
        for part,rows in [('oof',dev),('seen',seen)]:
            for r in rows:
                w.writerow([part,r['trip'],r['request'],r['n'],r['spread'],
                            *[r[field][m] for field in ('choices','errors','age') for m in ('slow','neural')],
                            r['choices'].get('rank'),r['errors'].get('rank'),r['choices'].get(by_trip.get(r['trip'])),
                            r['errors'].get(by_trip.get(r['trip']))])
    (out/'doppler.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    return result

if __name__=='__main__':
    info=run(ROOT/'run/replay13')
    for k in ('oof','flat','high','low','fixed_dev','seen'):
        print(k,info[k]['n'],{m:round(row['gain'],2) for m,row in info[k]['methods'].items()})
