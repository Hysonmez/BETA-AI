"""Predict the cost of starting now and the opportunity from waiting. No action output."""
import json, math
from pathlib import Path
from collections import deque
import numpy as np
from .task import ROOT,vector_forecast,ready
from .reliable import scale
CFG=ROOT/'model/policy08.json'
def inputs(g,w):
    g=np.asarray(g,dtype=np.float32)
    if g.shape[-2:]!=(20,3) or not np.isfinite(g).all():raise ValueError('gyro')
    p=np.sum(g*g,axis=-1)
    s=np.sqrt(.04+p.mean(axis=-1,keepdims=True))
    u=g/s[...,None]
    n=np.sqrt(p)/s
    r=vector_forecast(u,w)
    # 64 channels. Invariant to fixed rotation of the three sensor axes.
    x=np.concatenate([n,r,np.linalg.norm(np.diff(u,axis=-2),axis=-1)[...,-12:],
       (u[...,-1:,:]*u[...,-13:-1,:]).sum(-1),np.log(s),n.std(-1,keepdims=True),
       n[...,-5:].mean(-1,keepdims=True),np.linalg.norm(u[...,-5:,:].mean(-2),axis=-1,keepdims=True),
       np.linalg.norm(u[...,-10:,:].mean(-2),axis=-1,keepdims=True),n.min(-1,keepdims=True),
       n.max(-1,keepdims=True),np.linalg.norm(u.mean(-2),axis=-1,keepdims=True),
       np.linalg.norm(u[...,-3:,:].mean(-2),axis=-1,keepdims=True),
       np.linalg.norm(u[...,-2:,:].mean(-2),axis=-1,keepdims=True)],-1)
    return np.clip(x,-4,4).astype('f'),s
def tile(x):
    x=np.maximum(np.concatenate([x,-x],-1),0)*32
    return np.broadcast_to(x[...,None,None],x.shape+(4,4)).copy()
class Model:
    def __init__(self,motor='cpu'):
        import onnxruntime as ort
        if motor not in ('cpu','tidl8','tidl16'):raise ValueError(motor)
        self.motor=motor
        with np.load(ROOT/'model/task.npz') as z:self.w=z['w']
        self.cfg=json.loads(CFG.read_text())
        opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
        providers=['CPUExecutionProvider'];args=[{}]
        if motor!='cpu':
            path=ROOT/'model'/('v08-'+motor)
            if 'TIDLExecutionProvider' not in ort.get_available_providers() or not list(path.glob('*_net.bin')):
                raise RuntimeError('TIDL unavailable')
            providers.insert(0,'TIDLExecutionProvider')
            args.insert(0,dict(artifacts_folder=str(path),debug_level=0))
        self.net=ort.InferenceSession(str(ROOT/'model/decision08.onnx'),sess_options=opts,providers=providers,provider_options=args)
        self.net.disable_fallback()
        if self.net.get_providers()[0]!=providers[0]:raise RuntimeError('provider')
    def scores(self,g):
        x,s=inputs(g,self.w)
        y=self.net.run(None,{'x':tile(x[None])})[0][0,:,0,0]
        if y.shape!=(10,) or not np.isfinite(y).all():raise ValueError('net')
        return np.maximum(0,y)*s,float(s[0])
    def choose(self,g,j,cap=9):
        y,s=self.scores(g)
        return j==cap or y[0]<=y[cap-j]+self.cfg['margin']*s,float(y[0])
class Calibration:
    """Update after selected target becomes available, using only prior completed requests."""
    def __init__(self,cfg):
        self.cfg=cfg
        self.res=deque(maxlen=40)
    def upper(self,mu):
        q=self.cfg['quantile']
        if len(self.res)>=10:
            k=min(len(self.res),math.ceil(.90*(len(self.res)+1)))
            q=max(q,sorted(self.res)[k-1])
        return mu+q*scale(mu,self.cfg)
    def observe(self,mu,rms):
        if not math.isfinite(rms) or rms<0:raise ValueError('rms')
        self.res.append((rms-mu)/scale(mu,self.cfg))
class Online:
    def __init__(self,model):
        self.model=model
        self.reset()
    def reset(self):
        self.cal=Calibration(self.model.cfg)
        self.window=deque(maxlen=20)
        self.last=self.slot=self.pending=None
        self.count=0
    def push(self,t,g,rms):
        g=np.asarray(g,dtype='f')
        if g.shape!=(3,) or not np.isfinite(g).all() or not np.isfinite([t,rms]).all() or rms<0 or (self.last is not None and not .04<=t-self.last<=.16):
            self.reset()
            return dict(state='reset')
        self.last=t
        i=self.count;self.count+=1
        self.window.append(g.copy())
        if self.pending and i==self.pending[0]:
            self.cal.observe(self.pending[1],rms)
            self.pending=None
        if i%50==19:self.slot=0
        if self.slot is None:return dict(state='idle')
        j=self.slot
        choose,mu=self.model.choose(np.asarray(self.window),j)
        self.slot=None if choose else j+1
        if not choose:return dict(state='wait',slot=j)
        upper=self.cal.upper(mu)
        self.pending=i+2,mu
        return dict(state='selected',slot=j,estimate=mu,upper=upper,decision='oner' if upper<=1.5 else 'temkinli',past=len(self.cal.res))
