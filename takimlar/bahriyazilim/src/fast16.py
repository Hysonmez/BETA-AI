"""A 50 Hz diagnostic for the first available target. No actuation."""
import numpy as np

def fast_input(x,coarse=False):
    a=np.asarray(x,dtype='f')
    if a.ndim!=3 or a.shape[1:]!=(100,3) or not len(a) or not np.isfinite(a).all() or np.max(abs(a))>2000:
        raise ValueError('100 finite triplets expected')
    if coarse:a=np.repeat(a.reshape(-1,20,5,3).mean(2),5,axis=1)
    p=(a*a).sum(-1)
    scale=np.sqrt(.16+p.mean(1,keepdims=True))
    v=a/scale[...,None]
    norm=lambda z:np.sqrt((z*z).sum(-1))
    ln=np.log(scale)
    cols=[np.broadcast_to(ln,p.shape),np.log1p(np.sqrt(p)),norm(v)]
    for lag in (1,5,10,20):
        delta=v-np.concatenate([np.repeat(v[:,:1],lag,axis=1),v[:,:-lag]],1)
        cols.extend([norm(delta),(v*delta).sum(-1),norm(v+min(2,7/lag)*delta)])
    return np.ascontiguousarray(np.stack(cols,axis=1).clip(-7,7),dtype='f'),scale

def decode(z,s):
    if z.shape!=(len(s),3) or not np.isfinite(z).all():raise ValueError('output')
    return np.column_stack([s*np.expm1(z[:,:2].clip(0,6)),1/(1+np.exp(-z[:,2].clip(-30,30)))])

def decide(z):
    if z.ndim!=3 or z.shape[1:]!=(9,3) or not np.isfinite(z).all():raise ValueError('nine causal scores')
    take=(z[:,:,1]<=1.5)&(z[:,:,2]>=.90)
    return np.where(take.any(1),take.argmax(1),-1)
