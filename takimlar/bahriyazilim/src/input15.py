"""Shared past-only features. Last 20 blocks set scale for all context lengths."""
import numpy as np

def features(g, family):
    g=np.asarray(g,dtype=np.float32)
    if g.ndim!=3 or g.shape[1] not in (20,40,80) or g.shape[2]!=3 or not np.isfinite(g).all():
        raise ValueError("expected N x (20,40,80) x 3 gyro samples")
    if not len(g) or np.max(np.abs(g))>1000:
        raise ValueError("empty or out of range")
    p=(g*g).sum(-1)
    s=np.sqrt(.04+p[:,-20:].mean(-1,keepdims=True))
    a=g/s[...,None]
    r=np.sqrt(p)
    z=[r/s,np.broadcast_to(np.log(s),p.shape)]
    cards=[]
    for lag in [1,2,4,8]:
        prev=a[:,:-lag]
        now=a[:,lag:]
        pad=np.zeros_like(p[:,:lag])
        cross=np.concatenate((pad,(now*prev).sum(-1)),axis=1)
        diff=np.concatenate((pad,np.linalg.norm(now-prev,axis=-1)),axis=1)
        z.extend([cross,diff])
        if family!='gru':
            valid=np.broadcast_to(np.arange(g.shape[1])>=lag,p.shape)
            cards.append(np.stack(z[:2]+[np.log1p(r),r<=1.5,cross,diff,valid,np.full_like(p,lag/8)],axis=1))
    if family=='gru':
        x=np.stack(z,-1).clip(-6.,6.)
    elif family=='cnn':
        x=np.stack(cards,axis=2).clip(-6.,6.)*8
    else:
        raise ValueError('family')
    return np.ascontiguousarray(x,dtype=np.float32),s
