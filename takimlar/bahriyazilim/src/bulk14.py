"""Vectorized V1.1 pointwise Doppler features for an archive of completed windows."""
import numpy as np
from .quality11 import CAP, transform

def layout(lengths):
    n=np.asarray(lengths)
    if n.ndim!=1 or not len(n) or n.dtype.kind not in 'iu' or np.any(n<1) or np.any(n>CAP):
        raise ValueError('invalid buffer sizes')
    n=n.astype(int)
    ix=(np.cumsum(n)-n)[:,None]+np.arange(n.max())
    mask=np.arange(n.max())<n[:,None]
    return n,np.where(mask,ix,0),mask

def extract(data,scale):
    if any(len(v)!=len(g) for v,g in data):
        raise ValueError('misaligned velocity and gyro')
    n,ix,mask=layout([len(v) for v,g in data])
    v=np.concatenate([v for v,g in data]).astype(float,copy=False)
    g=np.concatenate([g for v,g in data]).astype(float,copy=False)
    if (v.shape!=(n.sum(),3) or g.shape!=(n.sum(),) or not np.isfinite(v).all()
            or not np.isfinite(g).all() or (g<0).any() or np.shape(scale)!=(24,)
            or not np.isfinite(scale).all() or (scale<=0).any()):
        raise ValueError('bad data')
    # Sentinels only for computing within-window statistics. No padding enters the model here.
    a=v[:,:2]
    b=np.log1p(g)
    vals=np.column_stack((a,b))
    u=np.sort(np.where(mask[:,:,None],vals[ix],np.inf),axis=1)
    i=np.arange(len(n))
    median=.5*(u[i,n//2]+u[i,(n-1)//2])
    mean=np.where(mask[:,:,None],a[ix],0.).sum(1)/n[:,None]
    med=np.repeat(median[:,:2],n,axis=0)
    avg=np.repeat(mean,n,axis=0)
    d=a-med
    norm=lambda x:np.sqrt(np.sum(x*x,axis=1))
    z=np.column_stack([a,med,avg,d,a-avg,np.abs(a),np.abs(d),norm(a),norm(d),norm(a-avg),
                       (a*d).sum(1),norm(med),norm(avg),v[:,2],np.abs(v[:,2]),b,b-np.repeat(median[:,2],n)])
    return transform(z.astype('f'),scale)

def best(scores,lengths):
    n,ix,mask=layout(lengths)
    if scores.shape!=(n.sum(),) or not np.isfinite(scores).all():
        raise ValueError('invalid score vector')
    return np.where(mask,scores[ix],np.inf).argmin(1).tolist()
