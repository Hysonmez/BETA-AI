"""Causal task timing recommendation. Inputs are completed 100 ms gyro means in deg/s."""
from pathlib import Path
from collections import deque
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
PAST=20
SLOTS=10

def encode(history):
    g=np.asarray(history,dtype=np.float32)
    if g.shape[-2:]!=(PAST,3) or not np.isfinite(g).all():
        raise ValueError('20 × 3 sonlu açısal hız gerekir')
    power=np.sum(g*g,axis=-1)
    scale=np.sqrt(.04+np.mean(power,axis=-1,keepdims=True))
    u=g/scale[...,None]
    # Norms and lagged inner products are unchanged by a fixed orthogonal basis change.
    terms=[np.sqrt(power)/scale, np.log(scale)]
    for lag in (1,2,4,8,12):
        terms.append((u[...,lag:,:]*u[...,:-lag,:]).sum(axis=-1))
    return np.concatenate(terms,axis=-1).astype('f'),scale

def vector_forecast(history,weights):
    # One shared temporal filter for all axes. No intercept tied to sensor coordinates.
    return np.linalg.norm(weights.T @ np.asarray(history,dtype='f'),axis=-1)

def ready(pred,scale,slot,policy):
    """Compare today's first available slot with a threshold or remaining estimates."""
    if not 0<=slot<SLOTS:
        raise ValueError('Karar sırası')
    if slot==SLOTS-1:
        return np.ones(pred.shape[:-1],dtype=bool)
    mode,threshold=policy
    if mode=='absolute':
        return pred[...,0] <= threshold
    if mode=='relative':
        return pred[...,0] <= threshold*scale[...,0]
    if mode=='rank':
        return pred[...,0] <= np.min(pred[...,1:SLOTS-slot],axis=-1)+threshold*scale[...,0]
    raise ValueError(mode)


class TaskModel:
    def __init__(self,folder=ROOT/'model'):
        import onnxruntime as ort
        with np.load(folder/'task.npz') as params:
            self.params=dict(params)
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=opts.inter_op_num_threads=1
        self.net=ort.InferenceSession(str(folder/'task.onnx'),sess_options=opts,
                                      providers=['CPUExecutionProvider'])
        self.policy=(self.params['blend_mode'].item(),self.params['blend_threshold'].item())
    def predict(self,history):
        x,scale=encode(history)
        out=self.net.run(None,{'x':x.reshape(-1,x.shape[-1])})[0]
        linear=vector_forecast(history,self.params['w'])
        weight=self.params['weight']
        y=(weight*out.reshape(x.shape[:-1]+(SLOTS,))*scale+
           (1-weight)*linear)
        if not np.isfinite(y).all():
            raise ValueError('Geçersiz hareket tahmini')
        return np.maximum(y,0.),scale


class Scheduler:
    """No hardware trigger. The caller must re-request after an interruption."""
    def __init__(self,task):
        self.task=task
        self.window=deque(maxlen=PAST)
        self.slot=None
        self.last=None
    def push(self,t,gyro,request=False):
        g=np.asarray(gyro,dtype='f')
        if (not np.isfinite(t) or g.shape!=(3,) or not np.isfinite(g).all()
            or (self.last is not None and not .04<=t-self.last<=.16)):
            self.window.clear()
            self.slot=self.last=None
            return {'state':'reset'}
        self.last=t
        self.window.append(g.copy())
        if len(self.window)<PAST:
            return {'state':'warming'}
        if request:
            if self.slot is not None:
                raise ValueError('Önceki istek devam ediyor')
            self.slot=0
        if self.slot is None:
            return {'state':'idle'}
        pred,scale=self.task.predict(np.asarray(self.window))
        slot=self.slot
        accept=bool(ready(pred,scale,slot,self.task.policy))
        self.slot=None if accept else slot+1
        return dict(state='schedule' if accept else 'wait',slot=slot,
                    estimate_deg_s=float(pred[0]),lead_blocks=1)
