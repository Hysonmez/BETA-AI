"""Development probes, not a holdout set. Run from team directory."""
import sys
from pathlib import Path
import math,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from aqua import Detector, Tracker


def trend(fn,n):
    t=Tracker(12)
    r=[t.update(i/5,fn(i/5,i)) for i in range(n)]
    return dict(kare=n,sure_verilen=sum(z['eta'] is not None for z in r),
                ilk_sure_sn=next((z['t'] for z in r if z['eta'] is not None),None),
                durum_degisimleri=sum(a['state']!=b['state'] for a,b in zip(r,r[1:])))


def optical(mode):
    d=Detector(mode)
    q=Tracker(12)
    a=[]
    for i in range(61):
        image=np.full((192,160,3),224,np.uint8)
        image[round(192-(3+i*.1)*12):]-=25
        a.append(q.update(i/5,*d.measure(image,16)))
    result=dict(golge_kare=61,olcum=sum(z['cm'] is not None for z in a),
                uyari_karesi=sum(z['state']=='near' for z in a))
    for deg in (-8,-5,0,5,8):
        image=np.full((288,320,3),220,np.uint8)
        delta=np.arange(288)[:,None]-180-(np.arange(320)[None,:]-160)*math.tan(math.radians(deg))
        image[delta>=0]-=10
        image[abs(delta)<=1.5]-=32
        result[f'meniskus_6cm_{deg}derece']=d.measure(image,16)[0]
    return result


if __name__=='__main__':
    report={k:optical(k) for k in ('edge','lr','cpu')}
    for rate in (.005,.01,.02,.03,.05):
        report[f'hiz_{rate}']=trend(lambda t,i:3+t*rate,600)
    for p in (3,6,10):
        report[f'yalpa_{p}']=trend(lambda t,i:6+math.sin(t*2*math.pi/p),400)
    for rate in (0.,.2):
        g=np.random.default_rng(42)
        report[f'gurultu_hiz_{rate}']=trend(lambda t,i:3+rate*t+g.normal(0,.15),3000 if not rate else 200)
    report['kayip']=trend(lambda t,i:3+.3*t if i%10 else None,126)
    print(json.dumps(report,indent=2,allow_nan=False))
