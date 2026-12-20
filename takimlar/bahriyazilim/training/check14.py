"""Offline verification of replays, measured O1 choices and timing evidence."""
import json
import numpy as np
from src.task import ROOT
from src.archive14 import Archive
from .eval14 import GROUPS,RESEARCH,replay,table,approve,Net,Candidate
from .score11 import read
from .select14 import Selector,score
from .inspect14 import diagnostics
from .jury11 import verify
from .live13 import report
from .check13 import compare

def require(condition,reason):
    if not condition:
        raise ValueError(reason)

def main():
    docs=ROOT/'docs/v14'
    for f in (ROOT/'dosyalar.sha256',docs/'lock.sha256',docs/'doppler.sha256'):
        verify(f)
    def get(f):
        return json.loads((docs/f).read_text())
    local=get('summary.json')
    board=get('board/cpu-choices.json')
    modes=('gru',)+RESEARCH
    groups={}
    net,gru=Net(),Candidate()
    for k in GROUPS:
        rows=groups[k]=replay(k,net,gru)
        out=table(rows)
        out['voyages']={key:table([r for r in rows if r['source']==key]) for key in sorted(set(r['source'] for r in rows))}
        compare(local[k],out,k)
        sig=[[r['source'],r['index'],[[r['methods'][m]['j'],r['methods'][m]['approve']] for m in modes]] for r in rows]
        require(sig==board[k],'CPU disagreement '+k)
        print(k,len(rows),'choices match',flush=True)
    compare(local['selection'],approve(local))
    compare(get('diagnostics.json'),diagnostics(groups))
    compare(get('board/doppler.json'),score(Selector()))
    events=[json.loads(line) for line in (docs/'board/events.jsonl').read_text().splitlines()]
    recorded=get('board/summary.json')
    for k,v in report(events).items():
        compare(recorded[k],v,k)
    result=get('board/durum.json')
    require(result['durum']=='basarili','official script')
    metric=result['sonuc']
    require(metric['ornek_sayisi']==len(groups['legacy']),'official request count')
    np.testing.assert_allclose(metric['metrik_degeri'],local['legacy']['methods']['gru']['gain'],atol=1.e-5)
    reference=Archive().choose([(t,v,g) for i in (12,13) for _,t,v,g,_,_ in read(i)])
    time=get('board/timing.json')
    for k,v in time.items():
        with np.load(docs/'board'/(k+'.npz'),allow_pickle=False) as a:
            uniq=len(np.unique(a['raw'],axis=0))
            require(uniq==v['distinct'] and len(a['raw'])==345,'raw '+k)
            require(v['bench']['input']==time['cpu']['bench']['input'],'different benchmark input')
            require(all(n==345 for n in v['nodes'].values()),'profile count')
            require((k=='cpu')==v['self_test']['passed'],'self test')
            if k!='cpu':
                require(uniq==1 and v['offload'],'TIDL diagnostic')
        q=get('board/bulk-'+k+'.json')
        require(q['different']==sum(r!=j for r,j in zip(q['choices'],reference)) and len(q['choices'])==len(reference),'selection')
        if k!='tidl8':
            require(q['choices']==reference,'different Doppler choices')
    fast=get('board/fast14.json')
    require(fast['choices']==reference==get('board/bulk-paired.json')['decisions'],'fast path')
    require(get('board/bulk-profile.json')==['TIDLExecutionProvider']*4,'no bulk offload')
    for phase in ('all','fast'):
        for method,d in fast[phase].items():
            rows=[r for r in fast['rows'] if r['phase']==phase and r['method']==method]
            require(len(rows)==(60 if phase=='fast' else 12),'sample count')
            for key in ('total','prepare','pick','score'):
                np.testing.assert_allclose(d[key],np.median([r[key] for r in rows]))
    print('STABIL 1.4 OK',sum(map(len,groups.values())),'requests',len(reference),'Doppler windows')
if __name__=='__main__':
    main()
