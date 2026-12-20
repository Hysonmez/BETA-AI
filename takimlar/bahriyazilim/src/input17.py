"""Twenty completed rotation-invariant blocks. No boat identity or future channel."""
import numpy as np

def encode(g):
    a=np.asarray(g,dtype=np.float32)
    if a.ndim!=3 or a.shape[1:]!=(20,3) or not len(a) or not np.isfinite(a).all() or np.max(abs(a))>1000:
        raise ValueError("20 completed gyro vectors required")
    dot=lambda x,y:(x*y).sum(-1)
    norm=lambda v:np.sqrt(dot(v,v))
    shift=lambda v,k:np.concatenate([np.repeat(v[:,:1],k,axis=1),v[:,:-k]],1)
    power=dot(a,a)
    s=np.sqrt(.04+power.mean(1,keepdims=True))
    v=a/s[...,None]
    u=norm(v)
    diff=v-shift(v,1)
    acc=diff-shift(diff,1)
    inp=[u,np.broadcast_to(np.log(s),u.shape),np.log1p(np.sqrt(power)),
         norm(diff),dot(diff,v),norm(acc),dot(acc,v),norm(v+2*diff),norm(v+2*diff+acc)]
    for lag in (2,3,5,9):
        change=v-shift(v,lag)
        inp.extend([norm(change),dot(change,v),norm(v+(2./lag)*change)])
    # Coherence and local jitter over 300 ms, including the most recent sample.
    smooth=(v+shift(v,1)+shift(v,2))/3
    inp.extend([norm(smooth),norm(v-smooth),norm(shift(smooth,2)-smooth)])
    return np.ascontiguousarray(np.stack(inp,-1).clip(-7,7),dtype='f'),s
