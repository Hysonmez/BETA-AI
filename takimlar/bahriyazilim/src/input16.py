"""Past-only, rotation-invariant input for STABIL V1.6."""
import numpy as np
from .features09 import features as base

def encode(g):
    a=np.asarray(g, dtype=np.float32)
    if a.ndim!=3 or a.shape[1:]!=(20,3) or not a.size or not np.isfinite(a).all() or abs(a).max()>1000:
        raise ValueError("20 completed finite gyro blocks required")
    x,s=base(a)
    # The extrapolations are features, never observations from t+1 or t+2.
    v=a/s[...,None]
    d=np.diff(v,axis=1,prepend=v[:,:1])
    d2=np.diff(d,axis=1,prepend=d[:,:1])
    norm=lambda z:np.sqrt((z*z).sum(axis=2))
    z=np.stack([norm(v+1.5*d), (v*d).sum(-1), norm(d2), (d2*v).sum(-1),
                np.log1p(norm(a)), (norm(a)<=1.5).astype('f')],axis=-1)
    return np.ascontiguousarray(np.concatenate((x,z),axis=-1).clip(-6,6),dtype='f'),s
