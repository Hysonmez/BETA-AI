"""Replay fixed 5Hz clips, keep raw images local to the input machine."""
import time, resource, sys, json, argparse
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'training'),str(root/'src')]
from cift_kiyas import PairNet,load_stream,Surface
from cift_takip import PairTracker
from panel6 import Diagnostics


def thermal():
    return [int(p.read_text())/1000 for p in sorted(Path('/sys/class/thermal').glob('thermal_zone*/temp'))]


def run(paths,mode,loops):
    model=PairNet(mode)
    clips=[load_stream(p) for p in paths]
    gap=.2
    start=time.monotonic()
    cpu=time.process_time()
    delay=[]
    counters=dict(frames=0,pump=0,profiles=0,forecasts=0,explained=0)
    samples=[]
    for _ in range(loops):
        for x,t,span,limit in clips:
            if not np.allclose(np.diff(t),gap):raise ValueError('5 Hz bekleniyor')
            ref=Surface()
            tracker=PairTracker(limit)
            diag=Diagnostics()
            for im,stamp in zip(x,t):
                wait=start+counters['frames']*gap-time.monotonic()
                if wait>0:time.sleep(wait)
                tick=time.monotonic()
                counters['frames']+=1
                now=float(stamp)
                if not ref.ready:
                    ref.add(im,now)
                    continue
                obs=ref.measure(model,im,span,now)
                r=tracker.observe(now,obs,im,span,ref.info)
                diag.update(r,tracker,span,limit,im,True)
                counters['pump']+=int(r['pompa']['durum']=='çalışıyor')
                counters['profiles']+=int((r.get('profil') or {}).get('available',False))
                counters['forecasts']+=int(bool(r.get('ongoru')))
                counters['explained']+=int(len(ref.info.get('oylar',[]))==10)
                delay.append((time.monotonic()-tick)*1000)
                if model.calls%50==1 or now==t[-1]:
                    samples.append(dict(call=model.calls,temp=thermal(),
                                        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return dict(counts=counters,calls=model.calls,wall=time.monotonic()-start,
                cpu=time.process_time()-cpu,ms=np.percentile(delay,[50,95,100]).tolist(),
                over200=sum(x>200 for x in delay),samples=samples)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('paths',type=Path,nargs='+')
    p.add_argument('--motor',choices=('cpu','tidl8'),default='cpu')
    p.add_argument('--tur',type=int,default=1)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not 1<=a.tur<=60:p.error('Tur 1–60 arasında olmalı')
    with a.out.open('x') as f:
        json.dump(run(a.paths,a.motor,a.tur),f,indent=2)
