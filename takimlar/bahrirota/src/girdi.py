"""Common preprocessing for CPU, TIDL, training and offline replay."""
import numpy as np

H, W = 192,160

def grid(rgb):
    h,w,c=rgb.shape
    if min(h,w)<64 or c!=3 or rgb.dtype!=np.uint8:
        raise ValueError('En az 64×64 RGB8 alan gerekli')
    if (h,w)==(H,W):
        return rgb
    # Area resize, independent of OpenCV. Average at destination boundaries.
    a=rgb
    for axis,n in enumerate((H,W)):
        a=np.moveaxis(a,axis,0)
        pts=np.linspace(0,len(a),n+1)
        i=pts.astype(int)
        sums=np.concatenate([np.zeros_like(a[:1],dtype='float32'),a.cumsum(0,dtype='float32')])
        v=sums[i]+a[i.clip(max=len(a)-1)]*(pts-i)[:,None,None]
        a=np.moveaxis(np.diff(v,axis=0)*(n/len(a)),0,axis)
    return np.rint(a).clip(0,255).astype('uint8')


# 16 RGB8 samples sum to <=4080. The sum and 1/16 are exact in float32.
_PREV = np.maximum(np.arange(H)-1, 0)
_ABOVE = np.maximum(np.arange(H)-3, 0)
_BELOW = np.minimum(np.arange(H)+2, H-1)


def strip_means(rgb):
    planes = np.ascontiguousarray(grid(rgb).transpose(2,0,1), dtype=np.float32)
    s = planes.reshape(3,H,10,16).sum(axis=-1)
    s *= 1/16
    return s


def tensor(rgb):
    return from_strips(strip_means(rgb))


def from_strips(s):
    out = np.empty((1,6,H,10), dtype=np.float32)
    np.subtract(s[:,_PREV], s, out=out[0,:3])
    np.subtract(s[:,_ABOVE], s[:,_BELOW], out=out[0,3:])
    out[0,:3] /= 24
    out[0,3:] /= 40
    return np.clip(out, -2, 2, out=out)
