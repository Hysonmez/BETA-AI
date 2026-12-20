"""Causal V1.10 paired replay. Only closed histories reach the policy."""
import argparse,hashlib,json,platform,time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from .replay19 import ALL,clips,check,cases,POHANG,ROOT,COLS as BASE,stats as base_stats
from .rapid19 import check_bundle
from .flow_refine110 import read
from src.upgrade110 import Team,EXTRA

DOC=ROOT/'docs/v110'
COLS=[*BASE,*EXTRA]

def signals(group,key,ix,g,y,t):
    raw=clips(group,key,ix,g,y,t)
    if group not in ('prior','seen','holdout'):return raw,None
    idx,x,true,delay,lead=read(key)
    np.testing.assert_array_equal(idx,ix)
    np.testing.assert_array_equal(x[:,120:,:3],raw[0])
    np.testing.assert_allclose(true,y,atol=3.e-5)
    np.testing.assert_allclose(delay,t,atol=1.e-5)
    np.testing.assert_allclose(lead,raw[1],atol=1.e-4)
    return raw,x

def verify():
    check_bundle()
    path=DOC/'locked.sha256'
    for line in path.read_text().splitlines():
        digest,key=line.split('  ',1)
        if hashlib.sha256((ROOT/key).read_bytes()).hexdigest()!=digest:
            raise ValueError('changed file '+key)
    return hashlib.sha256(path.read_bytes()).hexdigest()

def series(team,key,ix,g,y,t,raw=None,six=None):
    check(ix,g,y,t)
    team.reset()
    rows=[]
    for i,index in enumerate(ix):
        if i and key not in POHANG and index-ix[i-1]!=50:team.reset()
        longest=0.
        chosen=None
        start=time.perf_counter_ns()
        for slot in range(9):
            begin=time.perf_counter_ns()
            hf=raw[0][i,10*slot:10*slot+80] if raw is not None else None
            h=six[i,10*slot:10*slot+200] if six is not None else None
            e=team.step(g[i,slot:slot+20],slot,hf,h)
            end=time.perf_counter_ns()
            longest=max(longest,(end-begin)*1.e-6)
            if e['state']=='selected':
                if chosen is not None:raise RuntimeError('duplicate selection')
                chosen=e
                last_ms=(end-begin)*1.e-6
                elapsed=(end-start)*1.e-6
            if all(team.decisions):break
        if chosen is None or not all(team.decisions):raise RuntimeError('unresolved')
        # Outcome access starts here. No retries. Reference feedback cannot
        # begin another request until all four targets have closed.
        slots=[a['slot'] for a in team.decisions]
        team.finish(y[i,slots],t[i,slots])
        d=chosen
        j=slots[-1]
        feasible=(y[i]<=1.5)&(t[i]<=.9000001)
        lead=0. if raw is None else raw[1][i,j]
        rows.append([int(index),j,int(d['decision']=='oner'),d['estimate'],d['upper'],
            y[i,0],y[i,j],t[i,j],int(feasible.any()),elapsed,d['timing'],d['base_yes'],
            d['base_mu'],d['base_upper'],d['risk'],d['scale'],d['q'],*d['weights'],
            d['hf'],d['hf_prob'],d['hf_mu'],d['hf_upper'],d['reason'],(end-start)*1.e-6,
            longest,d['past'],int(feasible[:9].any()),d['earlier'],d['sparse'],d['mix'],
            d['physical'],d['wave'],d['residual'],d['strong'],lead,last_ms,*(d[k] for k in EXTRA)])
    a=np.asarray(rows,dtype='d')
    if a.shape!=(len(ix),len(COLS)) or not np.isfinite(a).all():raise ValueError('bad trace')
    return a


def stats(a):
    s=base_stats(a)
    offer=a[:,2]>0
    watch=a[:,COLS.index('watch')]>0
    if np.any(offer&watch) or np.any(a[offer,4]>1.5):
        raise ValueError('unbounded release')
    s.update(six=int(sum(a[:,38]==6)),inferences=int(sum(a[:,43])),
             extra_early=int(sum(a[:,24]==7)),watch_only=int(watch.sum()),
             watch_exceeded=int(sum(watch&(a[:,6]>1.5))))
    return s

def save(out,raw,board,digest,mode):
    summary={}
    for group in ALL:
        names=[k for k in raw if k.startswith('v110.'+group+'.')]
        if names:summary['v110.'+group]=stats(np.concatenate([raw[k] for k in names]))
    data=dict(board=board,machine=platform.machine(),numpy=np.__version__,runtime=ort.__version__,
        engine='CPUExecutionProvider',python=platform.python_version(),columns=COLS,
        lock=digest,mode=mode,summary=summary)
    np.savez_compressed(out/'trace.npz',**raw)
    (out/'metrics.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    return summary

def run(out,groups,board,mode='cpu'):
    digest=verify()
    team=Team()
    out.mkdir(parents=True,exist_ok=False)
    raw={}
    for group in groups:
        for key,*data in cases(group):
            raw_pair=signals(group,key,*data)
            a=series(team,key,*data,*raw_pair)
            raw['v110.'+group+'.'+key]=a
            print('done',group,key,len(a),flush=True)
        s=save(out,raw,board,digest,mode)['v110.'+group]
        print(group,s['n'],round(s['gain'],3),s['correct'],s['wrong'],s['late'],s['over20'],s['lead_failures'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--board',default='local')
    p.add_argument('--groups',nargs='+',choices=ALL,default=ALL)
    args=p.parse_args()
    if len(set(args.groups))!=len(args.groups):p.error('duplicate group')
    run(args.out,args.groups,args.board)
