"""Score frozen water experiments. Each trial, not each frame, is a sampling unit."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from cift74 import ARMS, PAIRS, COUNT, KINDS, ROOT, LIMIT
from deney74 import negative


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def need(ok, why):
    if not ok:
        raise ValueError(why)


def mean(data):
    return round(float(np.mean(data)),6) if len(data) else None


def dist(data):
    return np.percentile(data,[50,95,100]).round(5).tolist() if len(data) else None


def episodes(values):
    return [i for i,x in enumerate(values) if x and (not i or not values[i-1])]


def first(seq):
    return next((i for i,x in enumerate(seq) if x),None)


def errors(ref, pred):
    return [abs(cm-y) if cm is not None and y is not None else None
            for y,(cm,_,_) in zip(ref,pred)]


def quality(err):
    ok=[x for x in err if x is not None]
    return dict(frames=len(err),read=len(ok),missed=len(err)-len(ok),
                hit05=sum(v<=.5 for v in ok),hit03=sum(v<=.3+1e-9 for v in ok),
                mae=mean(ok),p95=round(float(np.percentile(ok,95)),5) if ok else None)


def check_trace(pred,size):
    need(len(pred)==size,'Frame count')
    for cm,state,pump in pred:
        need(cm is None or (np.isfinite(cm) and 0<=cm<=15),'Non-finite level')
        need(isinstance(state,str) and type(pump) is bool,'State')
        need(not pump or cm is not None,'Blind pump')


def watch_report(folder):
    meta=read(folder/'watch.json')
    data=rows(folder/'water.jsonl')
    need(meta['live_hdc'] and meta['engine']=='tidl8' and meta['seconds']==1800 and
         meta['frames']==len(data)==9000 and meta['elapsed']>=1799.9,'Incomplete watch')
    check_trace([r[3:6] for r in data],9000)
    for i,r in enumerate(data):
        level=negative(i/5)[0]
        need(i==r[0] and r[2]==(None if level is None else round(level,5)),'Unexpected test sequence')
        need(r[2] is None or r[2]<LIMIT,'Invalid negative')
    def positions(key):
        return [i/5 for i in episodes([r[4]==key if key!='pump' else r[5] for r in data])]
    dt=np.diff([r[1] for r in data])
    need(np.min(dt)>0,'Clock reversed')
    parts=[]
    for i in range(0,len(data),1500):
        block=data[i:i+1500]
        test=[r for r in block if r[2] is not None]
        parts.append(dict(start=i/5,states=dict(Counter(r[4] for r in block)),
                  dry_reads=sum(r[2] is None and r[3] is not None for r in block),
                  water=quality(errors([r[2] for r in test],[r[3:6] for r in test]))))
    return dict(duration=meta['elapsed'],near=positions('near'),alarm=positions('limit'),
                pump=positions('pump'),interval_s=dist(dt),parts=parts,
                wet=quality(errors([r[2] for r in data[1500:]],[r[3:6] for r in data[1500:]])),
                processing_ms=dist([r[6] for r in data]),end_to_end_ms=dist([r[7] for r in data]),
                over200=sum(r[7]>200 for r in data))


def evaluate(records,arm):
    total=[]
    positive=tp=wrong=early=early_only=tn_near=pos_near=tp_near=0
    delay=[]
    failed=[]
    shared=uncleared=0
    withdrawal=[]
    for item in records:
        ref=item['truth']
        pred=item['arms'][arm]
        total.extend(errors(ref,pred))
        crossing=first([v>=LIMIT for v in ref])
        alert=[r[1]=='limit' for r in pred]
        notice=[r[1]=='near' for r in pred]
        if crossing is None:
            # Both histories are identical up to wet frame 59 inclusive.
            shared+=int(any(notice[:60]))
            if any(notice):
                if notice[-1]:
                    uncleared+=1
                else:
                    last=max(i for i,v in enumerate(notice) if v)
                    withdrawal.append(max(0.,(last+1-59)/5))
            wrong+=int(any(alert))
            tn_near+=int(any(notice))
            if any(alert):
                failed.append([item['pair'],'negative_limit'])
        else:
            positive+=1
            early+=int(any(alert[:crossing]))
            pos_near+=int(any(notice[:crossing]))
            dt=first(alert[crossing:])
            if dt is not None:
                tp+=1
                tp_near+=int(any(notice[:crossing]))
                delay.append(dt/5)
            else:
                early_only+=int(any(alert[:crossing]))
                failed.append([item['pair'],'miss'])
    return dict(**quality(total),positive=positive,detected=tp,miss=positive-tp,
                pre_cross_limit=early,early_only=early_only,positive_near=pos_near,
                detected_with_near=tp_near,negative=len(records)-positive,false_limit=wrong,
                negative_near=tn_near,shared_near=shared,still_near=uncleared,
                last_near_end_after_stop_s=dist(withdrawal),delay_s=dist(delay),failures=failed)


def paired(records,control):
    # Paired cluster bootstrap: both branches of each tank remain together.
    groups={}
    hits={}
    for item in records:
        x,y=[errors(item['truth'],item['arms'][k]) for k in ('net',control)]
        diff=[a-b for a,b in zip(x,y) if a is not None and b is not None]
        groups.setdefault(item['pair'],[]).extend(diff)
        # Exploratory, unconditional hit rate. Missing observations count as misses.
        hits.setdefault(item['pair'],[]).extend(
            int(a is not None and a<=.5)-int(b is not None and b<=.5) for a,b in zip(x,y))
    arr=np.array([[sum(v),len(v)] for v in groups.values()],dtype=float)
    if not arr[:,1].sum():
        return None
    draws=np.random.default_rng(749).integers(len(arr),size=(5000,len(arr)))
    sums=arr[draws].sum(axis=1)
    ratios=sums[sums[:,1]>0]
    h=np.array([[sum(v),len(v)] for v in hits.values()],dtype=float)
    h_draws=h[draws].sum(axis=1)
    h_ci=np.percentile(100*h_draws[:,0]/h_draws[:,1],[2.5,97.5])
    hit=dict(extra=int(h[:,0].sum()),pp=round(float(100*h[:,0].sum()/h[:,1].sum()),6),
             ci95_pp=h_ci.round(6).tolist(),wins=int((h[:,0]>0).sum()),
             losses=int((h[:,0]<0).sum()),ties=int((h[:,0]==0).sum()))
    return dict(hit05=hit,common=int(arr[:,1].sum()),pairs=len(arr),
                delta=round(float(arr[:,0].sum()/arr[:,1].sum()),6),
                ci95=np.percentile(ratios[:,0]/ratios[:,1],[2.5,97.5]).round(6).tolist())


def a3k_report(obj):
    label=read(ROOT/'test-seti/gercek/cetvel.json')
    need(len(obj['t'])==len(set(obj['t']))==349 and set(obj['arms'])==set(ARMS),'A3K count')
    with np.load(ROOT/'test-seti/gercek/a3k.npz',allow_pickle=False) as clip:
        need(obj['t']==clip['t'][10:].tolist(),'Unexpected A3K time base')
    result={}
    for method,values in obj['arms'].items():
        check_trace(values,349)
        by_t=dict(zip(obj['t'],values))
        err=errors([cm for _,cm in label['cm']],[by_t[t] for t,_ in label['cm']])
        def alarm(state):
            return next((t for t,r in by_t.items() if r[1]==state),None)
        result[method]=dict(**quality(err),all_read=sum(x[0] is not None for x in values),
                            near=alarm('near'),limit=alarm('limit'))
    return result


def report(folder):
    info=read(folder/'run.json')
    data=rows(folder/'pairs.jsonl')
    need(len(data)==2*PAIRS and info['pairs']==PAIRS and
         info['calls']==349+2*PAIRS*(COUNT-10),'Incomplete set')
    need(info['engine'] in ('cpu','tidl8'),'Unexpected engine')
    methods=info['modes']
    need(methods==list(ARMS) or methods==['net'],'Unexpected methods')
    for i in range(PAIRS):
        left,right=data[2*i:2*i+2]
        need(left['prefix']==right['prefix'] and left['sha256']!=right['sha256'] and
             left['truth'][:60]==right['truth'][:60],'Pair mismatch')
        for crossed,item in enumerate([left,right]):
            need(item['pair']==i and item['kind']==KINDS[i%4] and item['crossed'] is bool(crossed)
                 and list(item['arms'])==methods,'Trial order')
            need(len(item['truth'])==COUNT-10 and bool(crossed)==(max(item['truth'])>=LIMIT),'Crossing')
            for method in methods:
                check_trace(item['arms'][method],COUNT-10)
                need(left['arms'][method][:60]==right['arms'][method][:60],'Future affected prefix')
    return dict(engine=info['engine'],a3k=a3k_report(read(folder/'a3k.json')),
                total={k:evaluate(data,k) for k in methods},
                conditions={kind:{k:evaluate([r for r in data if r['kind']==kind],k)
                                  for k in methods} for kind in KINDS},
                net_minus={k:paired(data,k) for k in methods[1:]})


if __name__=='__main__':
    import sys
    print(json.dumps(report(Path(sys.argv[1])),indent=2,allow_nan=False))
