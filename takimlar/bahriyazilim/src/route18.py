"""Causal, contextual full-feedback selector for frozen STABIL experts."""
from collections import deque
from dataclasses import dataclass
import numpy as np

NAMES = ('v17','v16','v14cap8')
LIMIT = 1.5
DEADLINE = .9000001


@dataclass(frozen=True)
class Policy:
    memory: int = 96
    minimum: int = 12
    half_life: float = 40.
    confidence: float = .85
    change_cost: float = .010
    use_context: bool = True

    def __post_init__(self):
        if not 2 <= self.minimum <= self.memory <= 96:
            raise ValueError('invalid memory')
        if not .1 <= self.half_life <= 500 or not 0 <= self.confidence <= 4 or not 0 <= self.change_cost <= 1:
            raise ValueError('invalid policy')


def context(history):
    g = np.asarray(history,dtype=np.float64)
    if g.shape != (20,3) or not np.isfinite(g).all() or np.max(abs(g))>1000:
        raise ValueError('twenty completed gyro vectors required')
    speed = float(np.sqrt(np.square(g).sum()/20))
    rough = float(np.sqrt(np.square(np.diff(g,axis=0)).sum()/19))/max(.15,speed)
    coherence = float(np.linalg.norm(g.mean(axis=0)))/max(.15,speed)
    return np.array([np.log1p(speed),rough,coherence])


class Router:
    """No voyage identifier or label in begin(). Observe only closed targets."""
    def __init__(self, policy=Policy()):
        self.policy=policy
        self.reset()

    def reset(self):
        self.history=deque(maxlen=self.policy.memory)
        self.pending=None
        self.current=0

    def begin(self, history):
        if self.pending is not None:
            raise RuntimeError('incomplete feedback')
        x=context(history)
        p=self.policy
        n=len(self.history)
        choice=0
        edge=effective=0.
        reason='warmup'
        if n >= p.minimum:
            h=np.asarray(self.history)
            w=np.exp2(-np.arange(n-1,-1,-1)/p.half_life)
            if p.use_context:
                dist=np.square((h[:,:3]-x)/[.55,.35,.45]).sum(axis=1)
                w*=np.exp(-.5*np.minimum(dist,60.))
            # Absolute mass is required as well as effective sample size.
            # A history consisting entirely of unrelated examples is no evidence.
            effective=float(w.sum()**2/(w@w))
            reason='unfamiliar'
            if w.sum()>=p.minimum*.45 and effective>=p.minimum*.70:
                w/=w.sum()
                diff=h[:,3:6]
                mean=w@diff
                sigma=np.sqrt((w@np.square(diff-mean))/max(1.,effective-1))
                # Shrink toward the incumbent. Require evidence against the fixed
                # reference even if an alternative has recently led the ranking.
                lower=mean-p.confidence*sigma
                harm=w@h[:,6:9]
                score=lower-np.where(np.arange(3)==self.current,0.,p.change_cost)
                score[0]=0.
                score[harm>1e-9]=-np.inf
                choice=int(np.argmax(score))
                edge=float(mean[choice])
                reason='paired_gain' if choice else 'reference'
        changed=self.current!=choice
        self.current=choice
        self.pending=x
        return dict(model=choice,past=n,edge=edge,switch=changed,rough=float(x[1]),
                    speed=float(np.expm1(x[0])),effective=effective,reason=reason)

    def observe(self,actual,delay,offers):
        if self.pending is None:
            raise RuntimeError('observation without request')
        a=np.asarray([actual,delay,offers],dtype=np.float64)
        if (a.shape!=(3,3) or not np.isfinite(a).all() or np.any(a<0)
                or not np.isin(a[2],(0,1)).all()):
            raise ValueError('invalid completed outcomes')
        value,wait,yes=a
        good=(value<=LIMIT)&(wait<=DEADLINE)
        bad=yes*~good
        loss=np.log1p(value)+.65*bad-.10*yes*good+.02*wait
        self.history.append(np.r_[self.pending,loss[0]-loss,bad-bad[0]])
        self.pending=None
