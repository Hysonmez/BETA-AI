"""Auxiliary six-axis full-lead model, not used in the primary benchmark."""
from .task import ROOT
from .predict09 import session
import json,hashlib
import numpy as np

SEEDS=(1721,1722)
DOC=ROOT/'docs/v17/high'
WEIGHTS=ROOT/'model/v17/high'

def transform(x):
    a=np.asarray(x,dtype='f')
    if a.ndim!=3 or not len(a) or a.shape[1:]!=(80,6) or not np.isfinite(a).all():raise ValueError('80 physical readings required')
    g=a[:,:,:3]
    acc=a[:,:,3:]
    if np.max(abs(g))>2000 or np.max(abs(acc))>200:raise ValueError('bad range')
    s=np.sqrt(.16+(g*g).sum(2).mean(1))[:,None,None]
    norm=lambda u:np.sqrt((u*u).sum(-1,keepdims=True))
    groups=[]
    axis=np.sqrt(.16+(g*g).mean(1,keepdims=True))
    for v in (g/s,(acc-acc.mean(1,keepdims=True))/.2,g/axis):
        b=v.reshape(-1,20,4,3)
        m=b.mean(2)
        d=b[:,:,2:].mean(2)-b[:,:,:2].mean(2)
        groups.extend([m,d,norm(m),norm(d)])
    groups.extend([np.broadcast_to(np.log(s),(len(a),20,1)),np.broadcast_to(np.log(axis),(len(a),20,3))])
    return np.ascontiguousarray(np.concatenate(groups,2).clip(-8,8),dtype='f'),s[:,0]

def infer(nets,h):
    x,s=transform(h)
    z=np.mean([net.run(None,{'x':x})[0] for net in nets],0).astype('d')
    if z.shape!=(len(x),15) or not np.isfinite(z).all():raise ValueError('forecast')
    return np.c_[s*np.expm1(z[:,:2].clip(0,7)),1/(1+np.exp(-z[:,2].clip(-24,24)))]

def models():
    out=[]
    for i in SEEDS:
        name=f'high-{i}.onnx'
        if hashlib.sha256((WEIGHTS/name).read_bytes()).hexdigest()!=json.loads((DOC/f'{i}.json').read_text())['sha256']:raise ValueError('weight integrity')
        out.append(session('v17/high/'+name))
    return out
