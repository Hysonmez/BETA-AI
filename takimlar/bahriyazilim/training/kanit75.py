"""Score the exact same sensor targets for both versions. No model fitting."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from istatistik73 import intervals
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ida import Climate75
from iklim7.dongu import olaylar
D=ROOT/'docs/v75'


def require(cond, label):
    if not cond:
        raise ValueError(label)


def score(rows, fresh):
    require(len(rows)==(600 if fresh else 1800),'Incomplete')
    gaps=np.diff([a['t'] for a in rows])
    require(all(.5<=g<=1.5 for g in gaps),'Clock gap')
    model=Climate75()
    raw=np.array([a['sample'] for a in rows])
    traces=[]
    for i,a in enumerate(rows):
        b=a['air']
        require(b and b['source']=='hdc' and b['index']==i,'Invalid source')
        u=model.add(a['sample'],'archive')
        require(b['temp']==u['temp'] and b['rh']==u['rh'],'Unmatched sensor')
        require(b['heating_event']==u['heating_event'],'Event definition')
        require(b['warning']==u['warning' if fresh else 'warning73'],'Warning replay')
        if fresh:
            require(b['warning73']==u['warning73'],'Old warning replay')
        for key in (['pred72','pred75'] if fresh else ['pred72']):
            require((b[key] is None and i<9) or (i>=9 and np.allclose(
                u[key],b[key],atol=.00011,rtol=0)),'Prediction replay')
        traces.append(b if fresh else dict(u,pred72=b['pred72']))
    target=raw[39:]
    base=np.abs(target-raw[9:-30])
    errors={k:np.abs(target-np.array([a[key] for a in traces[9:-30]]))
            for k,key in [('v73','pred72'),('v75','pred75')]}
    errors['last']=base
    require(np.array_equal(errors['v73'][:,1],errors['v75'][:,1]),'Humidity changed')
    events=[i for i,a in enumerate(traces) if a['heating_event']]
    alarm={}
    for name,key in [('v73','warning73'),('v75','warning')]:
        warn=[i for i,a in enumerate(traces) if a[key]]
        m=olaylar(warn,events,len(rows))
        lead=[j-i for i,j in m['eslesme']]
        m.update(lead_median=float(np.median(lead)) if lead else None,alerts=warn)
        alarm[name]=m
    out=dict(samples=len(rows),targets=len(target),interval=np.percentile(gaps,[0,50,100]).round(5).tolist(),
             outside=sum(not a['in_range'] for a in traces),
             mae={k:v.mean(0).round(7).tolist() for k,v in errors.items()},rises=events,events=alarm)
    for k in ['v73','last']:
        out['minus_'+k]=dict(delta=(errors['v75']-errors[k]).mean(0).round(7).tolist(),
                             ci95=intervals(errors['v75'],errors[k],60))
    return out


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def audit():
    for line in (D/'girdi.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name)
    return dict(development=score(read(ROOT/'docs/v74/watch/air.jsonl'),False),
                prospective=score(read(D/'sensor.jsonl'),True))


if __name__=='__main__':
    out=audit()
    require(out==json.loads((D/'sonuc.json').read_text()),'Summary mismatch')
    for tag,m in out.items():
        print(tag,m['targets'],m['mae'])
        for name,r in m['events'].items():
            print(name,'eşleşme',len(r['eslesme']),'kaçan',len(r['kacan']),
                  'karşılıksız',len(r['karsiliksiz']),'eksik pencere',len(r['tamamlanmadi']))
