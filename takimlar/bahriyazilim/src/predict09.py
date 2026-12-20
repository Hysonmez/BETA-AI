"""Streaming-compatible predictors. One history per decision, never padded with future values."""
import json
import numpy as np
import onnxruntime as ort
from .task import ROOT, encode, vector_forecast
from .features09 import features

def harmonic_bank():
    # Fit a sinusoid plus a regularized constant, project to t+2 ... t+11.
    grid=np.arange(.35,1.81,.1)
    t=np.r_[np.arange(-19,1),np.arange(2,12)]/10
    phase=2*np.pi*grid[:,None]*t
    basis=np.stack([np.ones_like(phase),np.cos(phase),np.sin(phase)],-1)
    x=basis[:,:20]
    fit=np.linalg.solve(x.transpose(0,2,1)@x+.5*np.eye(3),x.transpose(0,2,1))
    return (basis@fit).astype('f'),grid
BANK,FREQ=harmonic_bank()

def harmonic(g):
    model=BANK[None]@g[:,None]
    loss=np.square(model[:,:,:20]-g[:,None]).sum((2,3))
    i=loss.argmin(1)
    return np.linalg.norm(model[np.arange(len(g)),i,20:],axis=2),FREQ[i]

def session(file):
    opt=ort.SessionOptions()
    opt.inter_op_num_threads=opt.intra_op_num_threads=1
    return ort.InferenceSession(str(ROOT/'model'/file),sess_options=opt,providers=['CPUExecutionProvider'])

class Forecast:
    def __init__(self,names):
        self.names=set(names)
        self.nets={k:session(k+'09.onnx') for k in ['tcn','gru'] if k in names}
        if 'v08' in names:self.nets['v08']=session('task.onnx')
        with np.load(ROOT/'model/task.npz') as z:self.w=z['w']
    def __call__(self,g):
        g=np.asarray(g,'f')
        if g.ndim!=3 or g.shape[1:]!=(20,3) or not np.isfinite(g).all():raise ValueError('history')
        x,s=features(g)
        p={}
        for name,net in self.nets.items():
            z=encode(g)[0] if name=='v08' else x
            p[name]=net.run(None,{'x':z})[0]*s
        if 'linear' in self.names or 'v08' in self.names:
            p['linear']=vector_forecast(g,self.w)
            if 'v08' in p:p['v08']=.75*p['v08']+.25*p['linear']
        if 'frequency' in self.names:p['frequency']=harmonic(g)[0]
        if not all(a.shape==(len(g),10) and np.isfinite(a).all() for a in p.values()):raise ValueError('scores')
        return p,s

def mix(pred,weights):
    return sum(pred[k]*v for k,v in weights.items())

class Candidate:
    motor='cpu'
    def __init__(self,settings=None):
        self.cfg=settings or json.loads((ROOT/'model/choice09.json').read_text())
        self.forecast=Forecast(self.cfg['weights'])
        self.fallback=False
    def scores(self,g):
        p,s=self.forecast(np.asarray(g)[None])
        return mix(p,self.cfg['weights'])[0],float(s[0,0])
    def choose(self,g,j,cap=9):
        if not 0<=j<=cap<=9:raise ValueError('slot')
        y,s=self.scores(g)
        return j==cap or y[0]<=min(y[1:cap-j+1])+self.cfg['margin']*s,float(y[0])
