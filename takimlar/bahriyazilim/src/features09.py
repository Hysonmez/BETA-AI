"""Rotation-invariant features from the past two seconds. No access to labels."""
import numpy as np

def features(g):
    g=np.asarray(g,dtype=np.float32)
    if g.shape[-2:]!=(20,3) or not np.isfinite(g).all():
        raise ValueError('history')
    p=(g*g).sum(-1)
    s=np.sqrt(.04+p.mean(-1,keepdims=True))
    a=g/s[...,None]
    channels=[np.sqrt(p)/s,np.broadcast_to(np.log(s),p.shape)]
    for lag in [1,2,4,8]:
        d=a[...,lag:,:]-a[...,:-lag,:]
        zeros=np.zeros_like(p[...,:lag])
        for v in [(a[...,lag:,:]*a[...,:-lag,:]).sum(-1),np.linalg.norm(d,axis=-1)]:
            channels.append(np.concatenate([zeros,v],-1))
    return np.stack(channels,-1).clip(-6,6).astype('f'),s
