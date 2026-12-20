"""Per-vessel calibration from closed targets only. No sample identifiers or persisted state."""
from collections import deque
from dataclasses import dataclass
from math import isfinite, log, exp, ceil
from statistics import median

LIMIT=1.5
MEMORY=48
MIN_SUPPORT=6

def clamp(v,a,b):
    return min(max(v,a),b)

@dataclass(frozen=True)
class Observation:
    request: int
    typical: float
    error: float
    miss: float
    risk: float
    confident_failure: bool
    mae_gain: float
    brier_gain: float

@dataclass(frozen=True)
class Estimate:
    n: int
    typical: float
    bias: float
    spread: float
    shift: float
    caution: bool
    trial_bias: float=0.
    trial_shift: float=0.

    def apply(self,mu,p,typical):
        point=max(0.,(mu+.15)*exp(self.bias)-.15)
        # Unexpected motion relative to the vessel's recent scale calls
        # for more headroom. This never changes the physical 1.50 limit.
        surge=0. if not self.typical else clamp((typical/self.typical-1.50)*.06,0.,.12)
        return point,point+self.spread+surge,clamp(p+self.shift*4*p*(1-p),0.,1.)

@dataclass(frozen=True)
class Probe:
    slot: int
    rough: bool
    typical: float
    mu: float
    prob: float
    corrected: float
    score: float
    upper: float
    support: int

class Memory:
    """A request has at most one vote per regime, even with nine candidate times."""
    def __init__(self,pad):
        self.pad=pad
        self.reset()

    def reset(self):
        self.count=0
        self.history=(deque(maxlen=MEMORY),deque(maxlen=MEMORY))

    def snapshot(self,rough,adapt=True):
        prior=self.pad if rough else .20
        bank=self.history[int(rough)]
        n=len(bank)
        if not adapt or n<MIN_SUPPORT:
            return Estimate(n,0.,0.,prior,0.,False)
        typ=median(s.typical for s in bank)
        alpha=n/(n+16.)
        trial_bias=alpha*clamp(median(s.error for s in bank),-.12,.12)
        trial_shift=alpha*clamp(sum(s.miss for s in bank)/n,-.14,.12)
        # Shadow corrections were computed before their labels existed.
        # Use them only if out-of-time paired loss improved across the bank.
        gain=sum(clamp(s.mae_gain,-.10,.10) for s in bank)
        p_gain=sum(s.brier_gain for s in bank)
        bias=trial_bias if n>=2*MIN_SUPPORT and gain>.001*n else 0.
        shift=trial_shift if n>=2*MIN_SUPPORT and p_gain>.00025*n else 0.
        # Use one signed underestimation per request near the calm threshold.
        # Large off-regime speeds must not govern a near-zero uncertainty band.
        near=sorted(s.risk for s in bank if isfinite(s.risk))
        pad=prior
        if len(near)>=MIN_SUPPORT:
            w=len(near)/(len(near)+12.)
            pad=(1-w)*prior+w*clamp(near[ceil(.85*len(near))-1],.08,.48)
        warning=all(s.confident_failure for s in list(bank)[-2:])
        return Estimate(n,typ,bias,pad,shift,warning,trial_bias,trial_shift)

    def settle(self,probes,values,delays,snapshots):
        if len(probes)!=len(values) or len(values)!=len(delays):
            raise ValueError('incomplete references')
        groups=([],[])
        seen=set()
        for h,y,t in zip(probes,values,delays):
            if (h.slot in seen or h.slot not in range(9)
                    or not all(isfinite(v) for v in (h.mu,h.prob,h.typical,y,t))
                    or min(h.mu,h.typical,y,t)<0 or not 0<=h.prob<=1):
                raise ValueError('bad observation')
            seen.add(h.slot)
            if t<=.9000001:groups[int(h.rough)].append((h,float(y)))
        self.count+=1
        for r,bank in enumerate(self.history):
            while bank and bank[0].request<=self.count-MEMORY:bank.popleft()
            items=groups[r]
            if not items:continue
            frozen=snapshots[r]
            err=[];miss=[];g=[];pg=[];near=[]
            for h,y in items:
                p=h.prob
                z=float(y<=LIMIT)
                err.append(clamp(log((y+.15)/(h.mu+.15)),-.7,.7))
                miss.append(z-p)
                trial=max(0.,(h.mu+.15)*exp(frozen.trial_bias)-.15)
                confidence=clamp(p+frozen.trial_shift*4*p*(1-p),0.,1.)
                g.append(abs(h.mu-y)-abs(trial-y))
                pg.append((p-z)**2-(confidence-z)**2)
                if h.mu<=1.8:near.append(y-h.mu)
            best,value=max(items,key=lambda pair:pair[0].prob)
            bank.append(Observation(self.count,median(h.typical for h,_ in items),median(err),
                       sum(miss)/len(items),median(near) if near else float('nan'),
                       best.prob>=.60 and value>LIMIT,sum(g)/len(g),sum(pg)/len(pg)))
