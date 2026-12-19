"""One future time window, fixed V7.3, no feedback from future samples."""
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
from puan74 import rows, need, dist
from ida import Climate
from iklim7.ufuk import hazirla
from iklim7.dongu import olaylar
from istatistik73 import intervals


def replace_horizon(model,pencere,yontem=None,cnn=None):
    centers=hazirla(pencere)[0]
    return tuple(centers*2)


def offline(data):
    state=Climate()
    preds=[]
    for item in data:
        if not item['air']:
            state=Climate(state.tracker.cnn)
            preds.append(None)
        else:
            preds.append(state.add(item['sample'],'archive')['pred72'])
    return preds


def assess(data):
    need(len(data)>=40,'Too short')
    times=[r['t'] for r in data]
    gaps=np.diff(times)
    need(np.min(gaps)>0,'Unordered data')
    missing=sum(not r['air'] for r in data)
    valid=[r for r in data if r['air']]
    for r in valid:
        a=r['air']
        need(a['source']=='hdc' and all(abs(x-y)<.00006 for x,y in zip(
             r['sample'],[a['temp'],a['rh']])),'Invalid HDC sample')
    pred=offline(data)
    with patch('iklim7.izle.uzun',replace_horizon):
        reduced=offline(data)
    errors={key:[] for key in ['panel','last','median5','no_horizon','v7']}
    warnings=[]
    events=[]
    delta=[]
    valid_times=[]
    for i,r in enumerate(data):
        a=r['air']
        if not a:
            continue
        if a['warning']:
            warnings.append(i)
        if a['heating_event']:
            events.append(i)
        need(bool(pred[i])==bool(a['pred72']),'Forecast alignment')
        if pred[i]:
            delta.extend(abs(u-v) for u,v in zip(pred[i],a['pred72']))
        if i<39:
            continue
        j=i-30
        if any(not k['air'] for k in data[j-9:i+1]) or any(not .5<=x<=1.5 for x in gaps[j-9:i]):
            continue
        current=data[j]['air']
        need(current['pred72'] and reduced[j] and current['index']+30==a['index'],'Forecast gap')
        baselines={'last':data[j]['sample'],
                   'median5':np.median([k['sample'] for k in data[j-4:j+1]],axis=0),
                   'panel':current['pred72'],'no_horizon':reduced[j],'v7':current['pred'][2:4]}
        for tag,val in baselines.items():
            errors[tag].append(np.abs(np.array(val)-np.array(r['sample'])))
        valid_times.append(i)
    need(delta and max(delta)<=.001 and valid_times,'Replay mismatch or empty')
    values={k:np.array(v) for k,v in errors.items()}
    contiguous=all(y==x+1 for x,y in zip(valid_times,valid_times[1:]))
    comp={}
    for tag,err in values.items():
        need(np.isfinite(err).all(),'Nonfinite values')
        comp[tag]=dict(mae=err.mean(0).round(6).tolist(),
                       delta=(values['panel']-err).mean(0).round(6).tolist(),
                       ci95=intervals(values['panel'],err,60) if contiguous and tag!='panel' else None)
    intact=not missing and all(.5<=x<=1.5 for x in gaps)
    return dict(samples=len(data),missing=missing,targets=len(valid_times),replay_max=round(max(delta),6),
                sample_interval=dist(gaps),outside=sum(not r['air']['in_range'] for r in valid),
                methods=comp,events=olaylar(warnings,events,len(data)) if intact else None,
                min=np.min([r['sample'] for r in valid],0).round(5).tolist(),
                max=np.max([r['sample'] for r in valid],0).round(5).tolist())


if __name__=='__main__':
    import sys
    print(json.dumps(assess(rows(sys.argv[1])),indent=2,allow_nan=False))
