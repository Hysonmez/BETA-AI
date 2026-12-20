"""CPU replay of the four archived groups on O1, using only de-identified IMU clips.
Reference decisions are checked separately after inference on the host.
"""
import argparse
import csv
import json
import platform
import time
from pathlib import Path
import numpy as np
from .flow_refine110 import read, ROOT
from .final21 import PROFILES, continuous, trial, voyages, segments, NEW, table
from src.upgrade21 import Team


def inputs(dimda=True):
    names=json.loads((ROOT/'data/refine110/manifest.json').read_text())
    for key in names:
        if key.startswith('fast-'): continue
        group=('seen' if key in ('DMIAN-12','DMIAN-13') else 'prior') if key.startswith('DMIAN-') else 'holdout'
        ix,x,y,t,_=read(key)
        for i,j in enumerate(ix):
            g=x[i,:,:3].astype('d').reshape(28,10,3).mean(1).astype('f')
            yield (group,key,int(j),not i or j-ix[i-1]!=50,g,x[i,120:,:3],x[i],y[i,:9],t[i,:9])
    if dimda:
        for key,t,x in voyages(NEW):
            yield from continuous('new',key,t,x,segments(t))


def run(out,dimda,names):
    import onnxruntime as ort
    out.mkdir(parents=True,exist_ok=False)
    meta=dict(mode='recorded',runtime=ort.__version__,machine=platform.machine(),numpy=np.__version__,
              provider='CPU',reports={})
    for name in names:
        a,c=PROFILES[name]
        team=Team(adapt=a,cautious=c)
        before=time.monotonic()
        rows=[]
        for group,key,i,reset,g,hf,h,y,t in inputs(dimda):
            if reset:team.reset()
            e,ms=trial(team,g,hf,h)
            slots=[d['slot'] for d in team.decisions]
            valid=(y<=1.5)&(t<=.9000001)
            prior=team.decisions[4]
            j=e['slot']
            if j!=slots[-1]:raise ValueError('public target mismatch')
            rows.append(dict(group=group,key=key,ix=i,slot=j,yes=int(e['decision']=='oner'),
                             ok=int(valid[j]),old_slot=prior['slot'],old_yes=int(prior['decision']=='oner'),
                             old_ok=int(valid[prior['slot']]),step_ms=round(ms,6)))
            team.finish(y[slots],t[slots])
        table(out/(name+'.csv'),rows)
        ms=np.array([r['step_ms'] for r in rows])
        stats=dict(n=len(rows),elapsed=time.monotonic()-before,p95_ms=float(np.percentile(ms,95)),
                   max_ms=float(max(ms)),over20=int(sum(ms>20)))
        for prefix in ('old_', ''):
            stats[prefix+'correct']=sum(r[prefix+'yes']*r[prefix+'ok'] for r in rows)
            stats[prefix+'wrong']=sum(r[prefix+'yes']*(1-r[prefix+'ok']) for r in rows)
        print(name,stats,flush=True)
        meta['reports'][name]=stats
        (out/'summary.json').write_text(json.dumps(meta,allow_nan=False,indent=2)+'\n')


def match(folder):
    data=json.loads((folder/'summary.json').read_text())
    result={}
    for name in data['reports']:
        def by_key(path):
            with path.open() as f:
                rows=[r for r in csv.DictReader(f) if r['group'] in ('prior','seen','holdout','new')]
            table={(r['group'],r['key'],int(r['ix'])):r for r in rows}
            if len(rows)!=len(table):raise RuntimeError('duplicate request')
            return table
        baseline=by_key(ROOT/'docs/v21/replay'/name/'requests.csv')
        got=by_key(folder/(name+'.csv'))
        if len(got)==1387:baseline={k:v for k,v in baseline.items() if k[0]!='new'}
        if set(got)!=set(baseline):raise RuntimeError('unmatched keys')
        cols='slot yes ok old_slot old_yes old_ok'.split()
        result[name]={'n':len(got),**{c:sum(got[r][c]!=baseline[r][c] for r in got) for c in cols}}
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--skip-dimda',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--profiles',nargs='+',choices=list(PROFILES),default=list(PROFILES))
    args=p.parse_args()
    if args.check:match(args.output)
    else:run(args.output,not args.skip_dimda,args.profiles)
