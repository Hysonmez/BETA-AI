"""A causal t+2 timing candidate. Withhold advice on faults. No actuator."""
from collections import deque
import math
import numpy as np
from .mission09 import Planner as Stream
from .model14 import LIMIT

def trend(g):
    """Damped extrapolation with bounded look-ahead, no future samples."""
    v=g[-1]
    d=(v-g[-4])/3
    return np.linalg.norm(v+(1.8*(1-.52**np.arange(2,12)))[:,None]*d,axis=1)

class Calibration:
    """One label per selected target. A prediction cannot train itself."""
    def __init__(self,active=True):
        self.active=active
        self.res=deque(maxlen=32)
        self.pending=None
        self.adjust=(1.,0.,0.)

    def observe(self,mu,rms):
        if self.pending is None or self.pending[0]!=mu:
            raise RuntimeError('no matching prediction')
        if not math.isfinite(rms) or rms<0:
            raise ValueError('invalid target')
        _,p,q=self.pending
        self.pending=None
        self.res.append((math.log((.1+rms)/(.1+mu)),float(rms<=LIMIT)-p,(rms-q)/(.1+mu)))
        n=len(self.res)
        if n>=4 and self.active:
            logs,delta,tail=np.asarray(self.res).T
            alpha=n/(n+12)
            factor=float(np.exp(np.clip(alpha*np.median(logs),-.27,.27)))
            correction=float(np.clip(alpha*delta.mean(),-.15,.15))
            rank=min(n,math.ceil(.9*(n+1)))
            extra=float(np.clip(alpha*sorted(tail)[rank-1],-.2,1.))
            self.adjust=(factor,correction,extra)

class Policy(Stream):
    """Modes are predeclared ablations. Only hybrid uses all three estimators."""
    def __init__(self,net,gru=None,mode='hybrid',weights=(.45,.30000000000000004,.25)):
        if mode not in ('raw','adapt','hybrid','simple') or (mode=='hybrid' and gru is None):
            raise ValueError('invalid policy')
        self.mode=mode
        self.gru=gru
        self.weights=weights
        super().__init__(net)

    def reset(self):
        self.history=deque(maxlen=20)
        self.pending=self.slot=self.last=None
        self.counter=0
        self.fault=False
        self.cal=Calibration(self.mode in ('adapt','hybrid'))

    def step(self,g,j,prediction=None,gru_pred=None):
        if not 0<=j<10 or self.cal.pending is not None:
            raise RuntimeError('unexpected slot or unsettled target')
        g=np.asarray(g,'f')
        if g.shape!=(20,3) or not np.isfinite(g).all() or np.any(np.abs(g)>1000):
            raise ValueError('invalid gyro')
        simple=trend(g)
        scale,bias,tail=self.cal.adjust
        if self.mode=='simple':
            mu=simple
            prob=(mu<=LIMIT).astype(float)
            q=mu
        else:
            a=self.model.predict(g) if prediction is None else prediction
            if a.shape!=(3,10) or not np.isfinite(a).all() or np.any(a<0) or np.any(a[1]>1) or np.any(a[2]<a[0]):
                raise ValueError('invalid forecast')
            mu,prob,q=a
        adjusted=np.maximum(0,(mu+.1)*scale-.1)
        score=float(np.clip(prob[0]+bias,0,1))
        high=max(float(adjusted[0]),float(q[0]+tail*(.1+mu[0])))
        cost=adjusted
        approve=score>=.90 and high<=LIMIT
        if self.mode=='hybrid':
            base=self.gru.scores(g)[0] if gru_pred is None else gru_pred
            if base.shape!=(10,) or not np.isfinite(base).all() or np.any(base<0):
                raise ValueError('invalid recurrent output')
            w1,w2,w3=self.weights
            cost=w1*base+w2*adjusted+w3*simple
            approve=approve and cost[0]<=LIMIT and simple[0]<=1.25*LIMIT
        take=bool(cost[0]<=min(cost[:10-j]))
        decision=('oner' if approve else 'temkinli') if take else 'bekle'
        if take:
            self.cal.pending=(float(mu[0]),float(prob[0]),float(q[0]))
        return dict(state='selected' if take else 'wait',decision=decision,slot=j,
                    estimate=float(mu[0]),corrected=float(adjusted[0]),upper=high,prob=score,
                    rank_score=float(cost[0]),past=len(self.cal.res),scale=scale,fallback=False)

    def evaluate(self,g,j):
        try:
            return self.step(g,j)
        except (ValueError,RuntimeError,FloatingPointError):
            return dict(state='selected',decision='temkinli',reason='model_fault',slot=j,
                        estimate=None,fallback=True)
