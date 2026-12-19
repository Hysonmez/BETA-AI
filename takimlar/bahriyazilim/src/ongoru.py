"""Secondary 15 s horizon estimate. Never drives the latch or pump."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import json

PATH = Path(__file__).resolve().parents[1]/'model'/'ongoru.json'


def features(history, limit):
    """51 levels over ten seconds, oldest first. Use block medians to suppress ripples."""
    a=np.atleast_2d(history)
    b=np.median(a[:,1:].reshape(len(a),10,5),axis=2)
    remaining=limit-np.median(a[:,-3:],axis=1)
    recent=(b[:,-1]-b[:,-4])/3
    early=(b[:,3]-b[:,0])/3
    return np.column_stack((remaining/4, np.diff(b,axis=1)*2, recent*2, early*2,
                            (recent-early)*5, (remaining/np.maximum(.04,recent)).clip(0,30)/15))


def estimate(x,weights):
    w,b,v,c=weights
    return np.tanh(x@w+b)@v+c


@lru_cache(maxsize=1)
def weights():
    return tuple(np.asarray(a,dtype=float) for a in json.loads(PATH.read_text()))


def forecast(trace, now, limit):
    # Never bridge missing input by fabricating levels. Restrict use to 5 Hz.
    if len(trace)<51:
        return None
    samples=list(trace)[-51:]
    t,cm=np.asarray(samples).T
    if (abs(t[-1]-now)>.01 or np.max(np.abs(np.diff(t)-.2))>.045
            or not 0<limit-cm[-1]<=6 or not np.isfinite(cm).all()):
        return None
    x=features(cm,limit)
    if x[0,10] < .08 or x[0,10]>1.2:
        return None
    y=estimate(x,weights())[0]
    return dict(sure_sn=round(float(np.clip(y[0]*20,0,30)),1),
                gecis_puani=round(float(np.clip(y[1],0,1)),3))
