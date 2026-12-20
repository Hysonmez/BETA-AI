"""Causal secondary proposals after a GRU refusal. No actuation or archive selection."""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np

from .mission10 import Planner
from .quality11 import LIMIT

HISTORY = 200
WARM = 100


def summarize(samples):
    """10 consecutive xyz gyro samples -> 23 location-free numbers, all deg/s."""
    x = np.asarray(samples, dtype=np.float64)
    if x.shape[-2:] != (10, 3) or not np.isfinite(x).all():
        raise ValueError('10 xyz samples needed')
    lead = x.shape[:-2]
    half = x.reshape(*lead, 2, 5, 3)
    return np.concatenate([
        x.reshape(*lead, 5, 2, 3).mean(-2).reshape(*lead, 15),
        half.mean(-2).reshape(*lead, 6),
        np.sqrt(np.sum(half**2, -1).mean(-1))
    ], axis=-1).astype('f')


@dataclass(frozen=True)
class Signal:
    estimate: float
    reserve: float
    noise: float
    background: float
    projection: float


class VesselFit:
    """Rolling ridge fit. Predict ten samples ahead of the intervening block.
    A training pair enters only when its entire target block has arrived.
    """
    def __init__(self, mode='adaptive'):
        if mode not in ('adaptive', 'static', 'threshold'):
            raise ValueError('unknown calibration mode')
        self.mode = mode
        self.xy = deque()
        self.lag = deque(maxlen=3)
        self.prev = None
        self.A = np.eye(10)*(.05*HISTORY)
        self.B = np.zeros((10, 5))
        self.sigma = deque(maxlen=HISTORY)
        self.speeds = deque(maxlen=WARM)

    def observe(self, summary):
        a = np.array(summary, dtype=np.float64, copy=True)
        if a.shape!=(23,) or not np.isfinite(a).all() or np.max(np.abs(a))>4000:
            raise ValueError('invalid summary')
        short = a[:15].reshape(5,3)
        first, last = a[15:21].reshape(2,3)
        head, tail = a[21:]
        if (min(head,tail)<0 or
            max(first@first-head*head,last@last-tail*tail)>1.e-5*(1+head**2+tail**2) or
            np.max(np.abs(short.mean(0)-.5*(first+last)))>1.e-5*(1+head+tail) or
            np.sum(short**2) > 2.5*(head**2+tail**2)*(1+1.e-5)+1.e-6):
            raise ValueError('inconsistent energy')
        v = math.sqrt((head**2+tail**2)*.5)
        sigma = math.sqrt(max(0.,tail**2-last@last))
        prev = self.speeds[-1] if self.speeds else 0.
        self.speeds.append(v)
        self.sigma.append(sigma)
        if self.prev is None:
            self.prev = short.copy()
            return v,tail,None
        x = np.vstack((self.prev,short)).T
        self.prev = short.copy()
        self.lag.append(x)
        if len(self.lag)==3:
            prev_x = self.lag[0]
            aa,bb = prev_x.T@prev_x,prev_x.T@short.T
            self.A += aa
            self.B += bb
            self.xy.append((aa,bb))
            if len(self.xy)>HISTORY:
                aa,bb = self.xy.popleft()
                self.A -= aa
                self.B -= bb
        if len(self.speeds)<WARM or v>LIMIT:
            return v,tail,None
        if self.mode=='threshold':
            return v,tail,Signal(v,0.,0.,0.,v)
        # Avoid mistaking a fast reversal through zero for settling.
        if tail>=head or v>=prev or first@last<=0 or (first@last)**2 < .5*(first@first)*(last@last):
            return v,tail,None
        proj = float(np.linalg.norm(last+2*(last-first)))
        background = float(np.median(self.speeds))
        if proj>LIMIT or background<=LIMIT:
            return v,tail,None
        if self.mode=='adaptive':
            coeff = np.linalg.solve(self.A,self.B)
            mu = float(np.sqrt(np.sum((x@coeff)**2)/5))
            floor = float(np.percentile(self.sigma,25))
        else:
            mu,floor = v,.30
        value,reserve = max(mu,float(tail)),max(sigma,floor)
        if not math.isfinite(mu) or value+reserve>LIMIT:
            return v,tail,None
        return v,tail,Signal(value,reserve,floor,background,proj)


def confirm(speed,tail,summary):
    # Last pre-target block only. Constant angular acceleration for two 50 ms steps.
    a,b=np.asarray(summary,dtype=np.float64)[15:21].reshape(2,3)
    forecasts=np.stack([2*b-a,3*b-2*a])
    projected=math.sqrt(float(np.sum(forecasts*forecasts))*.5)
    return speed<=LIMIT*.5 and tail<=LIMIT*2/3 and projected<=LIMIT,projected


class Adaptive:
    """Single-stream API. A GRU decision is immutable. New proposals are separate."""
    def __init__(self,model,mode='adaptive'):
        self.model,self.mode=model,mode
        self.reset()

    def reset(self):
        self.gru=Planner(self.model)
        self.fit=VesselFit(self.mode)
        self.n=0
        self.prev=None
        self.start=None
        self.origin=None
        self.open=False
        self.pending=None

    def fail(self,why):
        self.reset()
        return {'status':'reset','reason':why}

    def push(self,t,summary,request=None):
        try:
            return self._push(t,summary,request)
        except (TypeError,ValueError,OverflowError,FloatingPointError,np.linalg.LinAlgError):
            return self.fail('invalid')

    def _push(self,t,summary,request):
        if request is not None and not isinstance(request, (bool,np.bool_)):
            return self.fail('request')
        if not math.isfinite(t) or (self.prev is not None and not .04<=t-self.prev<=.16):
            return self.fail('time')
        v,tail,signal=self.fit.observe(summary)
        g=np.asarray(summary,dtype=float)[:15].reshape(5,3).mean(0)
        n=self.n
        self.n+=1
        self.prev=t
        if request is None:
            request=n%50==19
        if request:
            if self.pending or (self.start is not None and n-self.start<12):
                return self.fail('overlap')
            self.start=n
            self.open=False
            self.origin=t
        event=self.gru.push(t,g,v,request)
        if event.get('fallback') or event['state'] in ('reset','busy'):
            return self.fail('model')
        out={'status':'tracking','index':n,'rms':v}
        if self.pending is not None:
            if n!=self.pending+1:
                return self.fail('gap')
            keep,projection=confirm(v,tail,summary)
            out.update(status='confirmed' if keep else 'cancelled',check_projection=projection,
                       target=self.pending+2,slot=self.pending-self.start)
            self.pending=None
            return out
        if event['state']=='selected':
            out['primary']=event
            self.open=event['decision']=='temkinli'
        if not self.open:
            return out
        slot=n-self.start
        if slot>9 or t-self.origin>.9000001:
            self.open=False
            return out
        if signal is not None:
            self.pending=n
            self.open=False
            out.update(status='provisional',target=n+2,slot=slot,signal=vars(signal))
        return out
