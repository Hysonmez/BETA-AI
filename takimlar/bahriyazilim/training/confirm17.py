"""Batch-one CPU replay. Results remain separate from the main t+2 evaluation."""
import argparse,csv,hashlib,json,platform,time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from src.confirm17 import Predictor,release,ROOT,DOC,DATA,BUDGET_NS,LIMIT,L,SEEDS

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def build(dm,waves,out):
    """Optional local reconstruction. Inputs are existing verified public IMU files."""
    from .eval14 import datasets
    from .fetch11 import partition
    out.mkdir(parents=True,exist_ok=True)
    sources=[]
    def add(group,key,h,t,ix,y,delay):
        # For candidate j=0, readings 120..199 are available at the
        # early decision and 128..207 at confirmation. Target starts at 210.
        # j=8 ends at index 287, still two unused samples before target.
        ends=10*(ix+1)
        x=h[ends[:,None]+np.arange(-L,88)].copy()
        x[:,:,3:]-=x[:,0:1,3:]  # fixed first reading, no future-dependent centering
        target=ends[:,None]+10*(1+np.arange(10))
        true=np.sqrt((h[target[:,:,None]+np.arange(10),:3]**2).sum(3).mean(2))
        done=t[target+9]
        np.testing.assert_allclose(true,y,atol=2.e-5,rtol=1.e-5)
        np.testing.assert_allclose(done-done[:,:1],delay,atol=1.e-5)
        rows=ends[:,None]+np.arange(-L,88)
        sample_time=np.rint((t[rows]-t[rows[:,:1]])*1.e9).astype('int64')
        start=np.rint((t[target]-t[rows[:,:1]])*1.e9).astype('int64')
        f=out/(key+'.npz')
        np.savez_compressed(f,x=x.astype('f'),ns=sample_time,start=start,
                            y=true,dt=done-done[:,:1],ix=ix.astype('int64'))
        sources.append(dict(key=key,group=group,n=int(len(ix)),sha256=digest(f)))
    for name in ('prior','seen'):
        for key,ix,g,y,dt in datasets(name):
            i=int(key[-2:])
            source=dm/f'{i}-imu1.npy'
            ref=json.loads((ROOT/f'docs/dm11-{i}.json').read_text())
            if digest(source)!=ref[f'{partition(i)}/trajectory_{i:02d}/imu1_data.npy']:
                raise ValueError('DMIAN checksum')
            a=np.load(source,allow_pickle=False)
            h=np.c_[np.rad2deg(a[:,3:6]),a[:,:3]]
            add(name,key,h,a[:,6]-a[0,6],ix,y,dt)
    for item in json.loads((ROOT/'docs/v16/fast/cuts.json').read_text()):
        if item['cut'].startswith('cut-fast-'):continue
        key=item['key']
        f=waves/(key+'.raw')
        if digest(f)!=item['sha256']:raise ValueError('CANOE checksum')
        a=np.loadtxt(f.read_bytes().splitlines()[1:-1],delimiter=',',usecols=range(7))
        t=(a[:,0]-a[0,0])/1.e6
        h=np.c_[np.rad2deg(a[:,1:4]),a[:,4:]]
        ok=(np.diff(t,prepend=-.01)>0)&(np.diff(t,prepend=-.01)<=.04)
        b=np.arange(0,len(t)-309,500)
        ix=np.array([i for i in b if ok[i:i+310].all() and (abs(np.diff(t[i+9:i+310:10])-.1)<.06).all()])//10+19
        with np.load(ROOT/'docs/v16/fast'/item['cut'],allow_pickle=False) as z:
            add('canoe',key,h,t,ix,z['y'],z['t'])
    (out/'manifest.json').write_text(json.dumps(sources,indent=2)+'\n')

def load(row,folder=DATA):
    f=folder/(row['key']+'.npz')
    if digest(f)!=row['sha256']:raise ValueError('clip checksum')
    with np.load(f,allow_pickle=False) as z:
        if set(z.files)!={'x','ns','start','y','dt','ix'}:raise ValueError('fields')
        x,ns,start,y,dt,ix=(z[k] for k in ('x','ns','start','y','dt','ix'))
    n=row['n']
    if (x.shape!=(n,168,6) or ns.shape!=(n,168) or ix.shape!=(n,)
        or not (start.shape==y.shape==dt.shape==(n,10))
        or not all(np.isfinite(q).all() for q in (x,ns,start,y,dt,ix))
        or np.any(np.diff(ns,axis=1)<=0) or np.any(np.diff(start,axis=1)<=0)
        or np.any(start[:,:9]<=ns[:,87::10]) or np.any(np.diff(dt,axis=1)<=0)
        or np.any(dt[:,0]!=0) or np.any(y<0) or np.any(np.diff(ix)<50)):
        raise ValueError('invalid clip')
    return x,ns,start,y,dt,ix

def choose(model,history,late,clock=time.perf_counter_ns):
    """Only fixed-length past windows reach the two heads. No retry after veto."""
    costs=[]
    for j in range(9):
        a=10*j
        tic=clock()
        z=model.infer(history[a:a+L],10)
        hit=z.provisional if late else z.strict
        costs.append(clock()-tic)
        if hit:
            if not late:return j,z,z,costs
            tic=clock()
            confirmation=model.infer(history[a+8:a+8+L],2)
            costs.append(clock()-tic)
            return j,z,confirmation,costs
    return -1,None,None,costs

def audit(selection,late,ns,start,y,dt):
    """Post-choice audit on recorded clocks. Never feeds a decision."""
    j,first,z,elapsed=selection
    row=dict(slot=j,provisional=int(j>=0 and late),p_initial=None,p=None,upper=None,median=None,
             offered=0,state='no_candidate',lead_ms=None,compute_ms=None,delay_ms=None,
             actual=None,error=0,late=0,correct=0,passed=0)
    if j<0:return row
    first_idx=L-1+10*j
    k=first_idx+(8 if late else 0)
    end=int(ns[k])
    begin=int(start[j])
    # Each call in the planning loop must finish before its successor.
    state=release(z,end,end+elapsed[-1],begin)
    if z.strict:
        for b in range(j):
            idx=L-1+10*b
            if elapsed[b]>=min(BUDGET_NS,int(ns[idx+10]-ns[idx])):
                state='opportunity_expired'
        if late and elapsed[-2]>=min(BUDGET_NS,int(ns[k]-ns[first_idx])):
            state='proposal_expired'
        if dt[j]>.9000001:state='late_target'
    actual=float(y[j])
    timely=bool(dt[j]<=.9000001)
    row.update(p_initial=first.probability,p=z.probability,upper=z.upper,median=z.median,
               offered=int(z.strict),state=state,lead_ms=(begin-end)*1e-6,compute_ms=elapsed[-1]*1e-6,
               delay_ms=float(dt[j]*1000),actual=actual,error=int(z.strict and actual>LIMIT),
               late=int(z.strict and not timely),correct=int(z.strict and actual<=LIMIT and timely),
               passed=int(state=='within_budget'))
    return row

def quantile(seq):
    if not len(seq):return None
    return {k:float(v) for k,v in zip(('min','median','p95','p99','max'),np.percentile(seq,[0,50,95,99,100]))}

def stats(rows):
    offered=[r for r in rows if r['offered']]
    use=[r for r in rows if r['passed']]
    count=lambda k,seq:sum(r[k] for r in seq)
    return dict(n=len(rows),opportunities=count('opp',rows),provisional=count('provisional',rows),
                offered=len(offered),wrong=count('error',offered),late=count('late',offered),correct=count('correct',offered),
                reasons={a:sum(r['state']==a for r in rows) for a in sorted({r['state'] for r in rows})},
                passed=len(use),passed_correct=count('correct',use),passed_wrong=count('error',use),
                proposal_to_start_ms=quantile([r['lead_ms'] for r in offered]),
                passed_to_start_ms=quantile([r['lead_ms'] for r in use]),
                passed_remaining_ms=quantile([r['lead_ms']-r['compute_ms'] for r in use]))

def run(out):
    out.mkdir(parents=True,exist_ok=False)
    model=Predictor()
    info=json.loads((DATA/'manifest.json').read_text())
    warm=load(info[0])[0][0,:L]
    for _ in range(8):model.infer(warm,10)
    rows=[]
    timing={'initial':[],'confirm':[]}
    for rec in info:
        x,ns,start,y,dt,ix=load(rec)
        for i,h in enumerate(x):
            for late in ((False,True) if i%2==0 else (True,False)):
                result=choose(model,h,late)
                costs=result[-1]
                if late and result[0]>=0:
                    timing['confirm'].append(costs[-1])
                    costs=costs[:-1]
                timing['initial'].extend(costs)
                audit_row=audit(result,late,ns[i],start[i],y[i],dt[i])
                rows.append(dict(group=rec['group'],key=rec['key'],origin=int(ix[i]),
                    method='confirm2' if late else 'early10',
                    opp=int(np.any((y[i]<=LIMIT)&(dt[i]<=.9000001))),**audit_row))
    with (out/'decisions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    summary={}
    for field in ('group','key'):
        for label in sorted({r[field] for r in rows}):
            for method in ('early10','confirm2'):
                result=stats([r for r in rows if r[field]==label and r['method']==method])
                summary[label+'.'+method]=result
                if field=='group':
                    print(label,method,*[result[k] for k in ('n','offered','correct','wrong','passed','passed_correct','passed_wrong')],flush=True)
    timings={k:dict(n=len(t),ms=quantile(np.asarray(t)*1e-6)) for k,t in timing.items()}
    data=dict(machine=platform.machine(),python=platform.python_version(),onnxruntime=ort.__version__,
              numpy=np.__version__,batch=1,engine='CPUExecutionProvider',timings=timings,
              manifest=digest(DATA/'manifest.json'),weights=[digest(ROOT/f'model/v17/confirm/six-{k}.onnx') for k in SEEDS],
              results=summary)
    (out/'summary.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    return data

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--rebuild',type=Path,nargs=2,metavar=('DMIAN','CANOE'))
    a=parser.parse_args()
    if a.rebuild:build(*a.rebuild,a.out)
    else:run(a.out)
