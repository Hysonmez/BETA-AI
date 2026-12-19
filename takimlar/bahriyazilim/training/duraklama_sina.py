"""Compare the old and new trackers on identical synthetic level sequences."""
from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from cift_takip import PairTracker
from yuzey import SurfaceTracker


def compare(levels):
    new,old=PairTracker(12),SurfaceTracker(12)
    current,previous,pauses=[],[],[]
    for i,z in enumerate(levels):
        t=i/5
        r=new.update(t,z)
        s=old.update(t,z)
        if r['cm']!=s['cm'] or (r['state']=='limit')!=(s['state']=='limit'):
            raise AssertionError('Seviye veya eşik değişti')
        if r.get('plateau'):
            pauses.append(t)
        if r['state']=='near':
            current.append(t)
        if s['state']=='near':
            previous.append(t)
    return dict(yeni_kare=len(current),eski_kare=len(previous),
                duraklama_sayisi=len(pauses),ilk_uyari_farkli=int(current[:1]!=previous[:1]),
                erken_iptal=int(any(x<20 for x in pauses)),
                yeni_27_sonrasi=int(any(x>27 for x in current)),
                eski_27_sonrasi=int(any(x>27 for x in previous)))


def run():
    t=np.arange(230)/5
    result={}
    for seed in range(20):
        noise=np.random.default_rng(seed).normal(0,.012,len(t))
        stop=6+np.minimum(t,20)*.22
        wave=np.sin(t*4+seed)
        signals={'yavas':10.9+.03*t, 'normal':4+.22*t, 'dalga':4+.22*t+.42*wave,
                 'kes':stop, 'devam':stop+np.maximum(0,t-27)*.22, 'kesdalga':stop+.23*wave}
        for name,signal in signals.items():
            totals=result.setdefault(name,{})
            for k,v in compare(signal+noise).items():
                totals[k]=totals.get(k,0)+v
    return result


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
