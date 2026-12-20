"""Exploratory six-axis experiment. Never operates hardware or issues commands.

At the first step a target is provisional. Confirmation observes eight MORE
samples. This is not the primary STABIL forecast with a 10-sample lead.
"""
from dataclasses import dataclass
from numbers import Integral
import hashlib
import json
import numpy as np
from .task import ROOT
from .predict09 import session

GAPS=(10,5,2,0)
SEEDS=(1704,1705)
L=80
LIMIT=1.5
BUDGET_NS=20_000_000
DOC=ROOT/'docs/v17/confirm'
WEIGHTS=ROOT/'model/v17/confirm'
DATA=ROOT/'data/confirm17'

def inputs(h,mode='six'):
    """Gyro dps followed by acceleration m/s². Nominal 100 Hz, positive Z up."""
    h=np.asarray(h,dtype=np.float64)
    if h.ndim!=3 or not len(h) or h.shape[1:]!=(L,6) or mode not in ('six','gyro') or not np.isfinite(h).all():
        raise ValueError('expected a nonempty batch of 80 six-axis samples')
    if np.max(np.abs(h[:,:,:3]))>2000 or np.max(np.abs(h[:,:,3:]))>200:
        raise ValueError('IMU range')
    g=h[:,:,:3]
    a=h[:,:,3:]
    if mode=='gyro':a=a*0.
    st=np.sqrt(.25+np.mean(np.sum(g*g,axis=2),axis=1,keepdims=True))[:,:,None]
    u=g/st
    v=(a-a.mean(axis=1,keepdims=True))/.18
    def summarize(w):
        pair=w.reshape(len(w),40,2,3)
        mu=pair.mean(2)
        delta=pair[:,:,1]-pair[:,:,0]
        amp=np.sqrt((mu*mu).sum(2,keepdims=True))
        return [mu,amp,delta]
    logs=np.tile(np.log(st),(1,40,1))
    channels=np.concatenate(summarize(u)+summarize(v)+[logs],axis=2)
    return np.ascontiguousarray(channels.clip(-8,8).transpose(0,2,1),dtype='f'),st[:,0].astype('f')

@dataclass(frozen=True)
class Estimate:
    median: float
    upper: float
    probability: float

    @property
    def strict(self):
        return 0<=self.median<=self.upper<=LIMIT and .90<=self.probability<=1

    @property
    def provisional(self):
        return 0<=self.median<=self.upper and .50<=self.probability<=1

class Predictor:
    def __init__(self):
        self.models=[]
        for seed in SEEDS:
            name=f'six-{seed}'
            path=WEIGHTS/(name+'.onnx')
            info=json.loads((DOC/(name+'.json')).read_text())
            if hashlib.sha256(path.read_bytes()).hexdigest()!=info['sha256']:
                raise ValueError('model checksum')
            self.models.append(session('v17/confirm/'+path.name))

    def infer(self,window,gap):
        # No access to target timestamp, candidate labels or vessel identifier.
        if gap not in (10,2):raise ValueError('unsupported gap')
        x,s=inputs(np.asarray(window)[None])
        results=[]
        for engine in self.models:
            z=engine.run(None,{'x':x})[0]
            if z.shape!=(1,4,9) or not np.isfinite(z).all():raise ValueError('network output')
            a=z[0,GAPS.index(gap)]
            speeds=np.expm1(a[:2].clip(0,8))*s[0]
            prob=1/(1+np.exp(-a[2:3].clip(-30,30)))
            results.append(np.concatenate((speeds,prob)))
        return Estimate(*map(float,np.mean(results,axis=0)))

def release(estimate,read_ns,now_ns,target_start_ns):
    """A software deadline, given an independent scheduled start or None.

    A recorded first-sample timestamp can audit a replay AFTER choices are
    fixed. The unknown first sample of a free-running IMU is not a schedule.
    The caller must also enforce the per-request deadline.
    """
    if not isinstance(estimate,Estimate) or not estimate.strict:return 'abstain'
    if target_start_ns is None:return 'unscheduled'
    if not all(isinstance(x,Integral) and not isinstance(x,bool) and x>=0 for x in
               (read_ns,now_ns,target_start_ns)):return 'invalid_clock'
    if now_ns<read_ns:return 'invalid_clock'
    if now_ns-read_ns>=BUDGET_NS or now_ns>=target_start_ns:return 'expired'
    if target_start_ns-read_ns<BUDGET_NS:return 'insufficient_lead'
    return 'within_budget'
