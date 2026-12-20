"""Exactly disjoint 4-row histories in wide. No temporal dependence across rows."""
import numpy as np


SIZES=(1,16,32,96)


def pack(a,b):
    """Return one or more independent, zero-ended full batches. Float32 input."""
    if (a.ndim!=4 or a.shape[1:]!=(16,4,10) or a.dtype!=np.float32 or not len(a)
        or b not in SIZES or not np.isfinite(a).all()):
        raise ValueError('invalid array of histories')
    count=(len(a)+b-1)//b
    result=np.zeros((count,16,b,4,16),dtype='f')
    n=(len(a)//b)*b
    if n:
        result[:n//b,:,:,:,1:11]=a[:n].reshape(n//b,b,16,4,10).transpose(0,2,1,3,4)
    if n!=len(a):
        result[-1,:,:len(a)-n,:,1:11]=a[n:].transpose(1,0,2,3)
    return result.reshape(count,16,4*b,16)


def unpack(a,n):
    if (a.ndim!=4 or a.shape[1]!=30 or a.shape[3]!=4 or a.shape[2] not in SIZES
        or not 0<n<=a.shape[0]*a.shape[2] or (a.shape[0]-1)*a.shape[2]>=n):
        raise ValueError('invalid batched output')
    return a[:,:,:,1].transpose(0,2,1).reshape(-1,30)[:n].copy()
