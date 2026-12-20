"""Batch-one causal CPU replay. Expose only already closed samples to the policy."""
import argparse, hashlib, json, platform,time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from src.fusion19 import ROOT,DOC
from src.team19 import Team
from .replay18 import GROUPS,POHANG,cases,check,describe
from . import confirm17
ALL=GROUPS+('novel',)
COLS=['ix','slot','yes','mu','upper','first','selected','delay','possible','compute_ms',
      'model','base_yes','base_mu','base_upper','risk','scale','q','wave_weight','stop_weight',
      'physics_weight','hf','hf_prob','hf_mu','hf_upper','reason','total_ms','max_step_ms','past',
      'reachable','earlier','sparse','mix','physical','wave','residual','strong','lead_ms','last_step_ms']

def verify():
    path=DOC/'locked.sha256'
    for line in path.read_text().splitlines():
        digest,key=line.split('  ',1)
        if hashlib.sha256((ROOT/key).read_bytes()).hexdigest()!=digest:
            raise ValueError('changed file '+key)
    return hashlib.sha256(path.read_bytes()).hexdigest()

def clips(group,key,ix,g,y,t):
    if group in ('prior','seen','holdout'):
        rows=json.loads((confirm17.DATA/'manifest.json').read_text())
        item=next(a for a in rows if a['key']==key)
        x,ns,start,true,delay,idx=confirm17.load(item)
        np.testing.assert_allclose(true,y,atol=2e-5,rtol=1e-5)
        np.testing.assert_allclose(delay,t,atol=1e-5)
        x,ns,start=x[:,:160,:3],ns[:,:160],start[:,:9]
    elif group in ('legacy','fresh','canoe17'):
        from .raw19 import load
        item=load(group,key)
        if item is None:return
        x,ns,start,idx=item
    else:return
    n=len(ix)
    if (x.shape!=(n,160,3) or ns.shape!=(n,160) or start.shape!=(n,9) or
        not np.array_equal(ix,idx) or not np.isfinite(x).all() or
        not np.isfinite(start).all() or not np.isfinite(ns).all() or
        (np.diff(ns,axis=1)<=0).any() or (np.diff(start,axis=1)<=0).any()):
        raise ValueError('invalid raw clip')
    lead=(start-ns[:,79::10])*1.e-6
    if lead.min()<=20:raise ValueError('insufficient lead time')
    np.testing.assert_allclose(x.reshape(n,16,10,3).mean(2),g[:,12:28],rtol=2e-5,atol=3e-5)
    return x,lead

def series(team,key,ix,g,y,t,raw=None):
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
            e=team.step(g[i,slot:slot+20],slot,hf)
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
            d['physical'],d['wave'],d['residual'],d['strong'],lead,last_ms])
    a=np.asarray(rows,dtype='d')
    if a.shape!=(len(ix),len(COLS)) or not np.isfinite(a).all():raise ValueError('bad trace')
    return a

def stats(a):
    r=describe(a[:,:10])
    r.update(reachable=int(a[:,28].sum()),hf=int(a[:,20].sum()),earlier=int(a[:,29].sum()),
        strong=int(a[:,35].sum()),step95_ms=float(np.percentile(a[:,26],95)),
        total95_ms=float(np.percentile(a[:,25],95)),over20=int(sum(a[:,37]>20)),
        lead_failures=int(sum((a[:,2]>0)&(a[:,20]>0)&(a[:,37]+20>a[:,36]))),
        mae=float(abs(a[:,3]-a[:,6]).mean()))
    return r

def save(out,raw,board,digest,mode):
    summary={}
    for group in ALL:
        names=[k for k in raw if k.startswith('v19.'+group+'.')]
        if names:summary['v19.'+group]=stats(np.concatenate([raw[k] for k in names]))
    data=dict(board=board,machine=platform.machine(),numpy=np.__version__,runtime=ort.__version__,
        engine='CPUExecutionProvider',python=platform.python_version(),columns=COLS,
        lock=digest,mode=mode,summary=summary)
    np.savez_compressed(out/'trace.npz',**raw)
    (out/'metrics.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    return summary

def run(out,groups,board,mode):
    digest=verify()
    team=Team(mode)
    out.mkdir(parents=True,exist_ok=False)
    raw={}
    for group in groups:
        for key,*data in cases(group):
            signals=clips(group,key,*data) if mode!='blocks' else None
            a=series(team,key,*data,signals)
            raw['v19.'+group+'.'+key]=a
            print('done',group,key,len(a),flush=True)
        s=save(out,raw,board,digest,mode)['v19.'+group]
        print(group,s['n'],round(s['gain'],3),s['correct'],s['wrong'],s['late'],s['over20'],s['lead_failures'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--board',default='local')
    p.add_argument('--groups',nargs='+',choices=ALL,default=ALL)
    p.add_argument('--mode',default='full')
    args=p.parse_args()
    if len(set(args.groups))!=len(args.groups):p.error('duplicate group')
    run(args.out,args.groups,args.board,args.mode)
