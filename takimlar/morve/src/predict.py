"""MORVE ThermoSense — portable, causal inference. Python 3.10+ standard library."""
from collections import deque
from pathlib import Path
import math
import csv
import json
import struct
import time

from sense import KEYS, ZONES, NS

HORIZONS = (10, 30, 60)
HISTORY = 10
BASES = ('last', 'trend', 'ma5', 'ma11')
MODES = ('temp','all')
LEARNED = ('ridge','gb','mlp')
TOL = NS//4
SCHEMA = 'morve.thermosense.1'


def number(x):
    if x is None or x == '':
        return None
    out = float(x)
    return out if math.isfinite(out) else None


def hottest(row):
    vals = [row[k] for k in ZONES]
    return None if None in vals else max(vals)


def load_rows(path):
    items = []
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            row = {k:number(r[k]) for k in KEYS}
            row.update(t=int(r['t']),ns=int(r['ns']),cpu_pct=number(r.get('cpu_pct')),
                       mode=r.get('mode','UNKNOWN'),phase=r.get('phase',''))
            if items and (row['ns'] <= items[-1]['ns'] or row['t']<=items[-1]['t']):
                raise ValueError('Timestamps and indices must increase')
            items.append(row)
    if not items:
        raise ValueError('Empty sensor file')
    return items


def series_features(y):
    # Equally spaced, trailing observations only. Origin is the last reading.
    return [y[-1], sum(y[-5:])/5, sum(y)/11, sum((i-5)*v for i,v in enumerate(y))/110,
            y[-1]-y[0], max(y)-min(y)]


def inputs(hist):
    """No labels, future load, split identifier, CPU usage or clock value as features."""
    if len(hist)!=HISTORY+1:
        return None
    last = hist[-1]
    if any(r.get('phase') != last.get('phase') or last['t']-r['t'] != HISTORY-i
           or abs(last['ns']-r['ns']-(HISTORY-i)*NS)>TOL for i,r in enumerate(hist)):
        return None
    y = [hottest(r) for r in hist]
    if None in y:
        return None
    temp = series_features(y)
    for k in ZONES:
        temp += series_features([r[k] for r in hist])
    temp += [y[-1]-min(last[k] for k in ZONES)]
    extra = []
    for k in KEYS[3:]:
        vals = [r[k] for r in hist]
        if None in vals:
            return dict(temp=temp,all=None)
        extra += series_features(vals)
    return dict(temp=temp,all=temp+extra)


def valid_target(a,b,h):
    return (b['t']-a['t']==h and b.get('phase')==a.get('phase')
            and abs(b['ns']-a['ns']-h*NS)<=TOL and hottest(b) is not None)


def pairs(rows,h,complete=True):
    if h not in HORIZONS:
        raise ValueError('Unsupported forecast horizon')
    for i in range(HISTORY,len(rows)-h):
        a,b = rows[i],rows[i+h]
        if not valid_target(a,b,h):
            continue
        x = inputs(rows[i-HISTORY:i+1])
        if x and (not complete or x['all'] is not None):
            yield a,b,x


def baselines(x,h):
    last,avg5,avg11,slope = x['temp'][:4]
    return dict(last=last,trend=avg11+(5+h)*slope,ma5=avg5,ma11=avg11)


def dot(w,v):
    return sum(a*b for a,b in zip(w,v,strict=True))


def infer(model,x,h):
    method = model['method']
    if method in BASES:
        return baselines(x,h)[method]
    if h != model['h']:
        raise ValueError('Mismatched forecast horizon')
    vector = x[model['mode']]
    if vector is None:
        return None
    if method == 'gb':
        # sklearn's tree traversal rounds the input vector to binary32.
        v = struct.unpack('<%df'%len(vector),struct.pack('<%df'%len(vector),*vector))
        result = model['base']
        for tree in model['trees']:
            i = 0
            while tree[i][0]>=0:
                feature, threshold, left, right = tree[i]
                i = left if v[feature]<=threshold else right
            result += model['rate']*tree[i][1]
    else:
        z = [(a-b)/c for a,b,c in zip(vector,model['mean'],model['scale'],strict=True)]
        if method == 'ridge':
            result = dot(z,model['coef'])+model['bias']
        elif method == 'mlp':
            for i,(weights,bias) in enumerate(model['layers']):
                z = [dot(w,z)+b for w,b in zip(weights,bias,strict=True)]
                if i+1<len(model['layers']):
                    z = [math.tanh(a) for a in z]
            result = z[0]*model['y_scale']+model['y_mean']
        else:
            raise ValueError('Unknown model')
    if not math.isfinite(result):
        raise ValueError('Non-finite forecast')
    return result


def load_bundle(path):
    m = json.loads(Path(path).read_text(encoding='utf8'))
    if (m['schema']!=SCHEMA or m['history_s']!=HISTORY or m['primary_s']!=30
            or set(m['models'])!={str(h) for h in HORIZONS}):
        raise ValueError('Bad model contract')
    for h,model in m['models'].items():
        if model['method'] not in BASES+LEARNED or model.get('h',int(h))!=int(h):
            raise ValueError('Bad model identity')
    return m


def metrics(errors):
    e = sorted(abs(v) for v in errors)
    if not e:
        raise ValueError('No eligible forecasts')
    idx=(len(e)-1)*.95
    a,b=math.floor(idx),math.ceil(idx)
    return {'n':len(e),'mae':sum(e)/len(e),'rmse':math.sqrt(sum(x*x for x in e)/len(e)),
            'p95':e[a]+(idx-a)*(e[b]-e[a])}


class Tracker:
    def __init__(self,bundle):
        self.bundle = bundle
        self.history = deque(maxlen=HISTORY+1)
        self.pending = {}
        self.phase = None

    def step(self,row,timing=None):
        if row.get('phase')!=self.phase:
            self.history.clear()
            self.pending.clear()
            self.phase=row.get('phase')
        self.history.append(row)
        obs=hottest(row)
        resolved={}
        t=row['t']
        for h,origin,pred in self.pending.pop(t,[]):
            if valid_target(origin,row,h):
                resolved[str(h)]={'origin':origin['t'],'prediction':pred,'actual':obs,
                                  'error':pred-obs,'abs_error':abs(pred-obs)}
        for old in [k for k in self.pending if k<t]:
            self.pending.pop(old)
        if timing is not None:
            before=time.perf_counter_ns()
        x=inputs(list(self.history))
        if timing is not None:
            timing['features']=time.perf_counter_ns()-before
        out={}
        if x:
            for h in HORIZONS:
                if timing is not None:
                    before=time.perf_counter_ns()
                y=infer(self.bundle['models'][str(h)],x,h)
                if timing is not None and y is not None:
                    timing[str(h)]=time.perf_counter_ns()-before
                if y is not None:
                    out[str(h)]=y
                    self.pending.setdefault(t+h,[]).append((h,row,y))
        return {'max_C':obs,'pred':out,'resolved':resolved}
