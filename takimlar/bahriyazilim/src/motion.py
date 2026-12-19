"""Fixed, causal feature and target convention. Degrees and rad/s."""
import numpy as np
H = (5,10,20)
N = 32
F = 10
def angles(q):
    x,y,z,w=np.moveaxis(q,-1,0)
    return np.rad2deg(np.stack((np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),
        np.arcsin(np.clip(2*(w*y-z*x),-1,1))),-1))
def block_values(a):
    # Use the last timestamp for arrival time. Means are available only then.
    b=a[:len(a)//10*10].reshape(-1,10,11)
    norms=np.linalg.norm(b[:,:,1:5],axis=-1)
    dt=np.diff(b[:,:,0].ravel(),prepend=b[0,0,0]-.01).reshape(-1,10)
    ok=((dt>0)&(dt<=.15)&(norms>.98)&(norms<1.02)&np.isfinite(b).all(-1)).all(1)
    q=b[:,:,1:5]/np.maximum(norms[:,:,None],1e-8)
    v=np.concatenate([angles(q),b[:,:,5:]],-1).mean(1)
    return b[:,-1,0]-b[0,0,0],v.astype('f'),ok
def features(hist):
    a=hist.copy().astype('f')
    a[...,:2]-=a[...,-1:,:2]
    return np.swapaxes(a,-2,-1)
def windows(v,ok):
    idx=np.arange(N-1,len(v)-H[-1])
    mask=np.r_[0,np.cumsum(~ok)]
    return idx[mask[idx+H[-1]+1]==mask[idx-N+1]]
def gather(v,idx):
    hist=v[idx[:,None]+np.arange(1-N,1)]
    y=v[idx[:,None]+H,:2]-v[idx,None,:2]
    return features(hist),y
