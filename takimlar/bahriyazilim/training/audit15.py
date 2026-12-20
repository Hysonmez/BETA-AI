"""Replay decisions one at a time and account for the original baseline warm-up."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from src.predict15 import Predictor,band,one,MODES,TAGS,BASE,ROOT
from .compare15 import read,REPORT,GROUPS

def audit(data,record):
    tag=record['tag']
    lookup={(r['group'],r['source'],r['ix']):r for r in record['rows']}
    net=Predictor(tag)
    maxdelta=0.
    neq=[]
    count=0
    for (group,key),(ix,g,y,t) in data.items():
        if group=='cal':continue
        state=band(record['quantile'])
        for i,origin in enumerate(ix):
            if i and key not in ('04','05') and origin-ix[i-1]!=50:state=band(record['quantile'])
            for j in range(10):
                r=one(net,g[i,:80+j],j,state)
                if r['state']=='selected':break
            assert r['state']=='selected'
            other=lookup[group,key,int(origin)]
            state.observe(r['mu'],float(y[i,j]))
            if (j,r['approve'])!=(other['step'],other['advised']):
                neq.append((group,key,int(origin),j,other['step']))
            elif j==other['step']:
                maxdelta=max(maxdelta,abs(other['mu']-r['mu']))
            count+=1
    assert count==len(lookup)
    return dict(tag=tag,rows=count,decision_differences=neq,max_mu_error_on_matching=maxdelta)

def board_check(record):
    original=json.loads((ROOT/'docs/v14/board/cpu-choices.json').read_text())
    lookup={(k,r[0],r[1]):r[2][0] for k,rows in original.items() for r in rows}
    sample=[r for r in record['rows'] if r['group'] in GROUPS]
    orig=[lookup[r['group'],r['source'],r['ix']] for r in sample]
    return dict(rows=len(orig),slot_changes=sum(o[0]!=r['step'] for o,r in zip(orig,sample)),
                approval_changes=sum(o[1]!=r['advised'] for o,r in zip(orig,sample)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=ROOT/'run/pred15')
    p.add_argument('--ready',action='store_true')
    a=p.parse_args()
    data=read()
    results=[]
    folder=a.cache/'audit'
    folder.mkdir(parents=True,exist_ok=True)
    for m in MODES:
        path=a.cache/f'{m}.json'
        if a.ready and not path.exists():continue
        out=folder/(m+'.json')
        sig=hashlib.sha256(path.read_bytes()).hexdigest()
        if not a.ready or not out.exists() or json.loads(out.read_text())['sha256']!=sig:
            pred=json.loads(path.read_text())
            result=audit(data,pred)
            if m==BASE:result['matched_subset_vs_full_stream']=board_check(pred)
            result['sha256']=sig
            print(m,result['rows'],len(result['decision_differences']),result['max_mu_error_on_matching'],flush=True)
            out.write_text(json.dumps(result,indent=2)+'\n')
        results.append(json.loads(out.read_text()))
    if len(results)==len(MODES):
        (a.cache/'audit.json').write_text(json.dumps(results,indent=2)+'\n')
