"""Repeat all archived choices with the staggered live scheduler, without timeouts."""
from pathlib import Path
import hashlib
import csv,json
import argparse
import numpy as np
from .replay18 import DOC,ROOT,verify,cases,POHANG,NAMES
from .collect18 import GROUP_ORDER
from .timing18 import SETS,stepper
from src.paced18 import Scheduled


def evidence():
    for line in (DOC/'stream.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    summary=json.loads((DOC/'board/timing.json').read_text())
    with (DOC/'board/timing.csv').open() as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=409 or summary['n']!=409 or summary['lock']!=verify():
        raise ValueError('timing sample')
    pos=0
    with np.load(DOC/'board/trace.npz',allow_pickle=False) as z:
        for group,key,size in SETS:
            r=z[f'v18.{group}.{key}'][:size]
            for line,entry in zip(rows[pos:pos+size],r,strict=True):
                for name,i in [('ix',0),('slot',1),('yes',2),('model',10),('veto',15),('actual',6)]:
                    if float(line[name])!=entry[i]:
                        raise ValueError('timing choice changed')
            pos+=size
    for mode in ('joint','paced'):
        a=summary[mode]
        for k in ['release','peak','total','to_choice','last_slot']:
            x=[float(r[f'{mode}_{k}']) for r in rows]
            np.testing.assert_allclose(np.percentile(x,[50,95,100]),[a[k][j] for j in ['median','p95','max']])
        if a['slow_yes']!=sum(int(r['yes']) and float(r[f'{mode}_release'])>20 for r in rows):
            raise ValueError('slow count')
    for schedule in ('duration','paced'):
        d=json.loads((DOC/'board'/f'{schedule}.json').read_text())
        events=json.loads((DOC/'board'/f'{schedule}-events.json').read_text())
        c=d['counts']
        if (c['requests']!=1080 or c['blocks']!=53979 or c['missed_ticks']!=6 or
                sum(e[4] for e in events)!=c.get('delivered',0) or len(events)!=c['selected']+c.get('aborted',0)):
            raise ValueError('duration event log')
    print('409 paired release timings and both stationary logs checked')


def all_scheduled():
    verify()
    team=Scheduled()
    n=0
    with np.load(DOC/'board/trace.npz',allow_pickle=False) as z:
        for group in GROUP_ORDER:
            for k,ix,x,y,t in cases(group):
                tag='.'+group+'.'+k
                archive=z['v18'+tag]
                experts=[z[m+tag] for m in NAMES]
                team.reset()
                for i,index in enumerate(ix):
                    if i and k not in POHANG and index-ix[i-1]!=50:
                        team.reset()
                    yes,slot,*_=stepper(team,x[i])
                    r=archive[i]
                    if (slot,yes,team.route['model'],team.route['switch'],team.veto)!=(r[1],r[2],r[10],r[13],r[15]):
                        raise ValueError((tag,int(index)))
                    js=[]
                    for a,b in zip(team.decisions,experts,strict=True):
                        if (a['slot'],a['decision']=='oner')!=(b[i,1],b[i,2]):
                            raise ValueError('shadow drift')
                        js.append(a['slot'])
                    team.finish(y[i,js],t[i,js])
                    n+=1
    if n!=12496:raise ValueError('incomplete')
    print('Paced schedule matched every archived choice',n)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    evidence()
    if a.full:all_scheduled()
