"""CPU-only timing forecasts for V1.5. Does not replace the official timing path."""
import hashlib,json
import numpy as np
from .input15 import features
from .task import ROOT
from .predict09 import session
from .mission10 import VesselMargin,motion_scale

TAGS=tuple(f'{m}-{w}s' for w in (2,4,8) for m in ('gru96','cnn2','cnn4'))
BASE='v14-gru'
RECAL='v14-recal'
SIMPLE='trend'
MODES=(BASE,RECAL,SIMPLE)+TAGS
LIMIT=1.50

class Predictor:
    def __init__(self,tag):
        if tag not in MODES:raise ValueError('unknown model')
        self.tag=tag
        self.width=10*int(tag[-2]) if tag in TAGS else 20
        self.family='cnn' if tag.startswith('cnn') else 'gru'
        if tag==SIMPLE:return
        path='v15/'+tag+'.onnx' if tag in TAGS else 'gru09.onnx'
        if tag in TAGS:
            meta=json.loads((ROOT/'docs/v15'/f'{tag}.json').read_text())
            if hashlib.sha256((ROOT/'model'/path).read_bytes()).hexdigest()!=meta['onnx']['sha256']:
                raise ValueError('different weights')
        self.net=session(path)
    def forecast(self,history):
        g=np.asarray(history,dtype=np.float32)
        if g.ndim!=3 or g.shape[1:]!=(self.width,3) or not np.isfinite(g).all() or not len(g):
            raise ValueError('invalid history')
        if self.tag==SIMPLE:
            d=(g[:,-1]-g[:,-4])/3
            k=1.8*(1-.52**np.arange(2,12))
            return np.linalg.norm(g[:,-1,None,:]+k[None,:,None]*d[:,None,:],axis=-1)
        x,s=features(g,self.family)
        out=self.net.run(None,{'x':x})[0]
        if not np.isfinite(out).all() or out.shape!=(len(g),30 if self.family=='cnn' else 10):
            raise ValueError('invalid network response')
        if self.tag in (BASE,RECAL):return out*s
        log_pred=out[:,:10]/(4 if self.family=='cnn' else 1)
        return np.expm1(np.clip(log_pred,0,4))*s

def take(predictions,j):
    if not 0<=j<10:raise ValueError('step')
    return predictions[:,0]<=predictions[:,:10-j].min(axis=1)

def band(q):
    return VesselMargin(dict(quantile=float(q),floor=.04,slope=.16))

def upper(cal,history,mu):
    cal.pending_scale=motion_scale(history[-20:])
    return cal.upper(mu)

def one(net,available,j,cal):
    """One committed history only. Caller settles the result after the chosen block."""
    scores=net.forecast(available[-net.width:][None])
    if not take(scores,j)[0]:return {'state':'wait'}
    mu=float(scores[0,0])
    up=upper(cal,available,mu)
    return dict(state='selected',j=j,mu=mu,upper=up,approve=up<=LIMIT)
