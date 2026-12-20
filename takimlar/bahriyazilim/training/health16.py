"""Audit the real O1 soak trace, including late handoffs, gaps and order-dependent timing."""
import argparse
import gzip
import json,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from .live13 import quantiles
from .live16 import summary
from .guarded_live16 import summary as guarded
from src.task import ROOT

DOC=ROOT/'docs/v16/health'
def frames(root):
    f=root/'events.jsonl'
    h=f.open('rt') if f.exists() else gzip.open(str(f)+'.gz','rt')
    with h:
        for line in h:
            r=json.loads(line)
            yield r

def require(cond,msg):
    if not cond:raise ValueError(msg)

def latency(rows):
    return {key:quantiles([d[key] for d in rows]) for key in ('first_ms','last_ms','compute_ms')}

def process(root):
    result=json.loads((root/'summary.json').read_text())
    snapshots=json.loads((root/'load.json').read_text())
    rows=[]
    gaps=[]
    sections=defaultdict(list)
    prev=None
    pending={}
    last=-1
    num=reset=cal=0
    peaks=[]
    for event in frames(root):
        t=event['t']
        require(t>last,'time order')
        last=t
        if event['status']!='block':
            pending.clear()
            prev=None
            if event['status']=='calibrated':cal+=1
            elif event['status']=='reset':reset+=1
            else:raise ValueError('unknown phase')
            continue
        i=event['index']
        require(i==(0 if prev is None else prev['index']+1),'block sequence')
        require(np.linalg.norm(event['gyro'])<=event['rms']+1.e-6,'RMS')
        if prev:
            gap=(t-prev['t'])*1000.
            peaks.append(gap)
            if event['skipped'] or gap>110 or gap<90:
                gaps.append(dict(t=t,index=i,step_ms=round(gap,5),skipped=event['skipped'],
                              active=list(event['actions']),confirmation=list(event['feedback'])))
        prev=event
        num+=1
        sections[int(t//60)].append(event)
        if event['actions'] or event['feedback']:rows.append(event)
        for name in ('gru','stop'):
            if name in pending and pending[name]['due']==i:
                exp=pending.pop(name)
                actual=event['feedback'][name]
                require(all(actual[k]==exp[k] for k in ('request','slot','due','yes','mu','upper')),'rewritten choice')
                require(actual['actual']==event['rms'] and actual['valid']==(event['rms']<=1.5),'wrong feedback')
            else:require(name not in event['feedback'],'unsolicited')
            if name in event['actions']:
                v=event['actions'][name]
                require(name not in pending and v['request']%50==19 and v['due']==i+2,'target')
                require(v['slot']==i-v['request'] and v['yes']==(v['upper']<=1.50),'approval')
                pending[name]=v
    for k,v in [('blocks',num),('resets',reset),('calibrations',cal)]:
        require(result[k]==v,k)
    for k,v in summary(rows,{}).items():
        if isinstance(v,dict):
            for a,b in v.items():
                if isinstance(b,dict):
                    for d,c in b.items():require(abs(result[k][a][d]-c)<.0001,d)
                else:require(result[k][a]==b,a)
        else:require(result[k]==v,k)
    trace=[]
    for k,events in sorted(sections.items()):
        start,end=k*60.,(k+1)*60.
        marks=[v for v in snapshots if start<=v['s']<end]
        if len(marks)>1:
            a,b=marks[0],marks[-1]
            cpu=100*(b['busy']-a['busy'])/(b['ticks']-a['ticks'])
            temp=max(max(v['temperatures_C']) for v in marks)
        else:temp=cpu=None
        row=dict(minute=k+1,blocks=len(events),missed=sum(v['skipped'] for v in events),
                 cpu_pct=round(cpu,3) if cpu is not None else None,temp_max_C=temp,
                 rss_kb=marks[-1]['rss_kb'] if marks else None,
                 total_p95_ms=round(np.percentile([v['total_ms'] for v in events],95),5))
        for key in ('gru','stop'):
            act=[v['actions'][key] for v in events if key in v['actions']]
            row[key+'_count']=len(act)
            row[key+'_max_ms']=max((v['last_ms'] for v in act),default=None)
        trace.append(row)
    timing={}
    for m,name in enumerate(('gru','stop')):
        for order in (0,1):
            acts=[e['actions'][name] for e in rows if name in e['actions'] and ((e['index']//50)%2==m)==(order==0)]
            timing[name+('_first' if order==0 else '_second')]=dict(n=len(acts),**latency(acts))
    totals=[r['total_ms'] for block in sections.values() for r in block]
    audit=dict(interval_ms=quantiles(peaks),min_interval_ms=min(peaks),
               slow_over100=sum(t>100 for t in totals),block_read_to_finish_ms=quantiles(totals),
               first_to_last_mem_kb=[snapshots[0]['rss_kb'],snapshots[-1]['rss_kb']],
               temperatures_C=[max(snapshots[0]['temperatures_C']),max(snapshots[-1]['temperatures_C'])],
               missed_in_blocks=sum(r['missed'] for r in trace),timing=timing,interval_exceptions=gaps)
    require(audit['missed_in_blocks']<=result['missed_ticks'],'dropped tick mismatch')
    return audit,trace

def dump(dest,audit,trace):
    dest.mkdir(exist_ok=True,parents=True)
    (dest/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    with (dest/'minutes.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=trace[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(trace)

def check_guarded(root):
    d=guarded(list(frames(root)))
    ans=json.loads((root/'summary.json').read_text())
    for k,v in d.items():
        if isinstance(v,dict):
            for a,b in v.items():require(abs(ans[k][a]-b)<.0001,'guarded '+k)
        else:require(ans[k]==v,'guarded '+k)
    return ans

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path,help='directory containing long16/ and optionally liveguard/')
    parser.add_argument('--out',type=Path)
    a=parser.parse_args()
    audit,trace=process(a.root/'long16')
    if (a.root/'liveguard').is_dir():print('guarded',check_guarded(a.root/'liveguard')['verified'])
    if a.out:dump(a.out,audit,trace)
    print('verified',len(trace),'minute bins, missed ticks in blocks',audit['missed_in_blocks'])
