"""Replay the streaming decisions one slot at a time. Uses labels only after commitment."""
import argparse,hashlib,json,platform,time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from src.ensemble18 import Team
from src.route18 import NAMES
from src.task import ROOT
from .replay16 import POHANG,check,describe
from . import replay17

DOC=ROOT/'docs/v18'
GROUPS=tuple(replay17.OLD)+tuple(replay17.NEW)
COLS=['ix','slot','yes','mu','upper','first','selected','delay','possible','compute_ms',
      'model','past','edge','switch','rough','veto','total_ms','max_step_ms','speed','effective']


def verify():
    path=DOC/'locked.sha256'
    for line in path.read_text().splitlines():
        sha,name=line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('changed: '+name)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases(group):
    if group=='novel':
        from .novel18 import streams
        return streams()
    return replay17.cases(group)


def describe18(x):
    stats=describe(x[:,:10])
    if x.shape[1]==len(COLS):
        stats.update(models=dict(zip(NAMES,np.bincount(x[:,10].astype(int),minlength=3).tolist())),
                     switches=int(x[:,13].sum()),veto=int(x[:,15].sum()),
                     avoided=int(((x[:,15]==1)&(x[:,6]>1.5)).sum()),
                     lost=int(((x[:,15]==1)&(x[:,6]<=1.5)&(x[:,7]<=.9000001)).sum()),
                     step95_ms=float(np.percentile(x[:,17],95)),over20=int(sum(x[:,17]>20)),
                     total95_ms=float(np.percentile(x[:,16],95)))
    return stats


def trial(team,x):
    decision_ms=None
    longest=0.
    start=time.perf_counter_ns()
    for step in range(9):
        begin=time.perf_counter_ns()
        event=team.step(x[step:step+20],step)
        now=time.perf_counter_ns()
        longest=max(longest,(now-begin)*1.e-6)
        if event['state']=='selected':
            if decision_ms is not None:
                raise RuntimeError('duplicate release')
            decision_ms=(now-start)*1.e-6
        if all(team.decisions):
            break
    if decision_ms is None or not all(team.decisions):
        raise RuntimeError('no selection')
    return decision_ms,(now-start)*1.e-6,longest


def series(team,key,ix,g,y,t):
    check(ix,g,y,t)
    team.reset()
    rows={name:[] for name in (*NAMES,'v18')}
    for i,index in enumerate(ix):
        if i and key not in POHANG and index-ix[i-1]!=50:
            team.reset()
        elapsed,total,longest=trial(team,g[i])
        # Accelerated replay only: settle all experts together after the final
        # target, before the next non-overlapping request.
        slots=[a['slot'] for a in team.decisions]
        values,delays=y[i,slots],t[i,slots]
        team.finish(values,delays)
        possible=bool(((y[i]<=1.5)&(t[i]<=.9000001)).any())
        for m,name in enumerate(NAMES):
            a=team.decisions[m]
            rows[name].append([int(index),slots[m],int(a['decision']=='oner'),a['estimate'],
                a['upper'],y[i,0],values[m],delays[m],int(possible),0.])
        r=team.route
        v=rows[NAMES[r['model']]][-1].copy()
        if team.veto:
            v[2]=0
        v[9]=elapsed
        rows['v18'].append(v+[r['model'],r['past'],r['edge'],int(r['switch']),r['rough'],
                                int(team.veto),total,longest,r['speed'],r['effective']])
    return {k:np.asarray(v,dtype='d') for k,v in rows.items()}


def metrics(raw,groups,board,digest):
    stats={}
    for group in groups:
        for name in (*NAMES,'v18'):
            tag=f'{name}.{group}'
            a=np.concatenate([v for k,v in raw.items() if k.startswith(tag+'.')])
            s=describe18(a)
            if name!='v18':
                for k in ('p50_ms','p95_ms','max_ms'):
                    s.pop(k,None)
            stats[tag]=s
    return dict(board=board,machine=platform.machine(),numpy=np.__version__,runtime=ort.__version__,
                python=platform.python_version(),engine='CPUExecutionProvider',lock=digest,
                columns=COLS,expert_timing='not profiled separately, column 9 is a placeholder',summary=stats)


def run(out,groups,board):
    digest=verify()
    out.mkdir(parents=True,exist_ok=False)
    raw={}
    team=Team()
    for n,group in enumerate(groups,1):
        for key,*data in cases(group):
            cube=series(team,key,*data)
            for name,r in cube.items():
                raw[f'{name}.{group}.{key}']=r
            print('done',group,key,len(cube['v18']),flush=True)
        info=metrics(raw,groups[:n],board,digest)
        s=info['summary']['v18.'+group]
        print(group,s['n'],round(s['gain'],3),s['correct'],s['wrong'],s['late'],s['veto'],s['models'],flush=True)
        np.savez_compressed(out/'trace.npz',**raw)
        (out/'metrics.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--groups',nargs='+',choices=GROUPS+('novel',),default=GROUPS)
    p.add_argument('--board',default='local')
    a=p.parse_args()
    if len(set(a.groups))!=len(a.groups):
        p.error('repeated group')
    run(a.out,a.groups,a.board)
