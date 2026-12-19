"""Ten-column robust image-plane profile and oscillation evidence."""
from collections import deque
from statistics import median
import numpy as np
from yuzey import strips, gray
from girdi import grid

X=np.arange(10)-4.5
COL=np.arange(10)
I,J=np.triu_indices(10,2)


def profile(image,span,rough):
    """Fit a waterline around the measured level. No inference on a lost track."""
    if rough is None:
        return None
    center=192*(1-rough/span)
    lo=max(4,int(center)-24)
    hi=min(188,int(center)+25)
    if hi<=lo:
        return None
    lines=strips(gray(grid(image)))
    s=np.vstack((np.zeros((1,10)),np.cumsum(lines,axis=0)))
    rows=np.arange(lo,hi)
    gradient=(s[rows+4]-2*s[rows]+s[rows-4])/4
    edges=np.abs(gradient)
    # Absolute intensity transitions, discounted away from the tracked surface.
    scores=edges.clip(0,45)/(1+((rows[:,None]-center)/18)**2)
    pick=scores.argmax(0)
    y=rows[pick]
    ok=edges[pick,COL]>=5
    valid=ok[I]&ok[J]
    result=dict(rows=[None]*10,available=False)
    if valid.sum()<6:
        return result
    slope=float(np.median(((y[J]-y[I])/(J-I))[valid]))
    mid=float(np.median((y-X*slope)[ok]))
    mask=ok&(abs(y-(mid+X*slope))<=3)
    result['rows']=[int(v) if usable else None for v,usable in zip(y,mask)]
    if mask.sum()<6 or not mask[:3].any() or not mask[-3:].any() or abs(slope)>5:
        return result
    slope=float(np.median(((y[J]-y[I])/(J-I))[mask[I]&mask[J]]))
    mid=float(np.median((y-X*slope)[mask]))
    if abs(mid-center)>12 or abs(slope)>5:
        return result
    heights=(1-(mid+X*slope)/192)*span
    if np.any((heights<0)|(heights>span)):
        return result
    result.update(available=True, angle=round(float(np.degrees(np.arctan(-slope/16))),2),
                  side=[round(float(v),3) for v in heights[[0,4,9]]],
                  center=round(float((1-mid/192)*span),3),
                  delta=round(float(heights[-1]-heights[0]),3))
    result['side'][1]=result['center']
    return result


class Motion:
    def __init__(self):
        self.q=deque(maxlen=45)

    def update(self,t,p):
        if not p or not p['available']:
            return 'belirsiz'
        if self.q and not 0<t-self.q[-1][0]<=.65:
            self.q.clear()
        self.q.append((t,p['center'],p['delta']))
        while t-self.q[0][0]>6:
            self.q.popleft()
        if t-self.q[0][0]<4:
            return 'izleniyor'
        signs=[1 if d>0 else -1 for _,_,d in self.q if abs(d)>.35]
        roll=sum(a!=b for a,b in zip(signs,signs[1:]))>=2
        early=[v for s,v,_ in self.q if s-self.q[0][0]<=1.2]
        late=[v for s,v,_ in self.q if t-s<=1.2]
        gain=median(late)-median(early)
        if roll:
            return 'yalpa ve yükseliş' if gain>.25 else 'yalpa'
        return 'yükseliş' if gain>.25 else 'düşüş' if gain<-.25 else 'dengeli'
