"""Champion + additive delayed calibration. Every attempted request is scored."""
import argparse,hashlib,json,os,time
from pathlib import Path
from .stable08 import Stable,ROOT,np
from .policy08 import Online,Calibration
from .gate08 import Additive

POHANG=['04','05']
EARLY=['20-16-07','21-11-31','28-14-13']
FRESH=['20-18-07','21-14-08','21-19-16','28-14-50','28-16-15']
COUNTS=dict(zip(POHANG+EARLY+FRESH,[96,96,60,60,60,401,399,14,227,273]))

class Production(Online):
    def reset(self):
        super().reset()
        self.cal=Additive(self.model.cfg)

def load(root,key):
    if key in POHANG:
        def read_pair(i):
            f=f'{key}-{i:03}.npz'
            with np.load(root/'ornekler'/f,allow_pickle=False) as x,np.load(root/'hedef'/f,allow_pickle=False) as y:
                return int(x['offset']),x['t'][-29:],x['g'],y['speed']
        ix,t,g,y=map(np.asarray,zip(*(read_pair(i) for i in range(96))))
    elif key in EARLY+FRESH:
        with np.load(root/'canoe'/f'trial-{key}.npz',allow_pickle=False) as d:
            ix,t,g,y=(d[k] for k in ('ix','t','g','speed'))
    else:raise ValueError('unknown source')
    n=COUNTS[key]
    if (ix.shape!=(n,) or not np.issubdtype(ix.dtype,np.integer) or (ix<0).any()
         or (np.diff(ix)<(205 if key in POHANG else 50)).any() or t.shape!=(n,29)
         or g.shape!=(n,29,3) or y.shape!=(n,10) or not all(np.isfinite(a).all() for a in (t,g,y))
         or not np.all((np.diff(t)>=.04)&(np.diff(t)<=.16)) or (y<0).any()):
        raise ValueError('invalid or overlapping trial')
    return ix,t,g,y

def decide(model,cal,g):
    for j in range(10):
        pick,mu=model.choose(g[j:j+20],j)
        if pick:
            upper=cal.upper(mu)
            return dict(slot=j,estimate=mu,upper=upper,decision='oner' if upper<=1.5 else 'temkinli',past=len(cal.res))
    raise RuntimeError('no selection')

def voyage(model,key,data):
    ix,t,g,y=data
    cal=Additive(model.cfg);fixed=Calibration(model.cfg);ratio=Calibration(model.cfg)
    rows=[]
    for i,index in enumerate(ix):
        if key not in POHANG and i and index-ix[i-1]!=50:
            cal=Additive(model.cfg);ratio=Calibration(model.cfg)
        start=time.perf_counter_ns()
        choice=decide(model,cal,g[i])
        elapsed=(time.perf_counter_ns()-start)*1e-6
        j,mu=choice['slot'],choice['estimate']
        choice.update(static=fixed.upper(mu),ratio=ratio.upper(mu))
        # The target belongs to block j+2. Next request begins at least 50 blocks later.
        measured=float(y[i,j])
        rows.append(dict(key=key,ix=int(index),ms=elapsed,delay=float(t[i,19+j]-t[i,19]),
                         first=float(y[i,0]),measured=measured,**choice))
        for rule in [cal,ratio]:rule.observe(mu,measured)
    return rows

def summary(rows):
    y=np.array([r['measured'] for r in rows]);initial=np.array([r['first'] for r in rows])
    if initial.mean()<=0:raise ValueError('zero reference')
    result=dict(n=len(rows),gain=float(100*(1-y.mean()/initial.mean())),immediate=float(initial.mean()),chosen=float(y.mean()),
                wait_s=float(np.mean([r['delay'] for r in rows])),better=int(sum(y<initial)),worse=int(sum(y>initial)),same=int(sum(y==initial)))
    for k in ['static','ratio','upper']:
        u=np.array([r[k] for r in rows])
        result[k]=dict(coverage=float(np.mean(y<=u)),accepted=int(sum(u<=1.5)),wrong=int(sum((u<=1.5)&(y>1.5))),
                       missed=int(sum((u>1.5)&(y<=1.5))),covered=int(sum(y<=u)))
    return result

def evaluate(root,dest,motor='cpu'):
    model=Stable(motor);rows=[]
    for k in COUNTS:
        rows.extend(voyage(model,k,load(root,k)))
        print(k,len(rows),flush=True)
    groups={'all':list(COUNTS),'pohang':POHANG,'prior':EARLY,'new':FRESH}
    report={name:summary([r for r in rows if r['key'] in keys]) for name,keys in groups.items()}
    times=[r['ms'] for r in rows]
    metric=dict(metrik_adi='ilk_firsata_gore_acisal_hiz_azalmasi_yuzde',metrik_degeri=report['all']['gain'],
      ornek_sayisi=len(rows),gecikme_ort_ms=float(np.mean(times)),gecikme_p95_ms=float(np.percentile(times,95)),
      ek_metrikler=dict(coverage=report['all']['upper']['coverage'],mean_wait_s=report['all']['wait_s'],
        external_gain=report['new']['gain'],external_n=report['new']['n'],pohang_gain=report['pohang']['gain']))
    dest.mkdir(parents=True,exist_ok=True)
    evidence=dict(motor=motor,providers=model.net.get_providers(),groups=report,rows=rows)
    for name,obj in [('kararlar',evidence),('sonuc',metric)]:
        (dest/(name+'.json')).write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
    return metric
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--motor',choices=['cpu','tidl8','tidl16'],default='cpu')
    parser.add_argument('--out',type=Path,default=Path(os.getenv('CIKTI_DIZINI',ROOT/'run/final08')))
    a=parser.parse_args()
    print(evaluate(Path(os.getenv('TEST_SETI',ROOT/'test-seti')),a.out,a.motor))
