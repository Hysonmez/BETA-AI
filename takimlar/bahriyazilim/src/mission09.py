"""One recommendation per request. Profile budgets are examples, never actuator commands."""
from collections import deque
from dataclasses import dataclass
import numpy as np
from .gate08 import Additive

@dataclass(frozen=True)
class Profile:
    blocks:int
    cap:int
    budget:float

PROFILES={
    'standard':Profile(1,9,1.5),
    'sonar':Profile(2,8,1.2),
    'photo':Profile(1,6,1.0),
    'water':Profile(5,5,1.5),
    'target':Profile(2,5,.8),
    'urgent':Profile(1,0,1.5)
}

class Planner:
    """Frame t is complete. t+1 is reserved. The first possible target starts at t+2."""
    def __init__(self,model,profile='standard'):
        self.model=model
        self.name=profile
        self.profile=PROFILES[profile]
        self.reset()

    def reset(self):
        self.cal=Additive(self.model.cfg)
        self.history=deque(maxlen=20)
        self.pending=None
        self.slot=None
        self.counter=0
        self.last=None
        self.fault=False

    def evaluate(self,g,j):
        b=self.profile.blocks
        end=self.profile.cap-j
        if not 0<=j<=self.profile.cap:raise ValueError('request slot')
        fallback=False
        try:
            y,s=self.model.scores(g)
            if not np.isfinite(y).all() or y.shape!=(10,) or (y<0).any() or not np.isfinite(s) or s<=0:
                raise ValueError('invalid output')
        except (RuntimeError,ValueError,FloatingPointError):
            # Limited degraded mode. Withhold approval even at timeout.
            fallback=True
            y=np.full(10,np.linalg.norm(g[-1]))
            s=float(np.sqrt(.04+(g*g).sum(-1).mean()))
        costs=np.sqrt(np.convolve(y.astype('d')**2,np.ones(b)/b,'valid'))[:end+1] if b>1 else y[:end+1]
        mu=float(costs[0])
        if fallback:
            take=end==0 or mu<=.75*s
        else:
            take=end==0 or mu<=min(costs[1:])+self.model.cfg['margin']*s
        reason=('model_fault' if fallback else 'immediate' if self.profile.cap==0 else 'deadline'
                if end==0 else 'lower_later' if not take else 'within_margin')
        upper=self.cal.upper(mu)
        # The single-block calibration is not a certified bound for longer tasks.
        decision='temkinli' if fallback or upper>self.profile.budget else 'oner'
        return dict(state='selected' if take else 'wait',slot=j,profile=self.name,estimate=mu,
                    upper=upper,reason=reason,decision=decision if take else 'bekle',
                    past=len(self.cal.res),forecast=costs.tolist(),fallback=fallback)

    def push(self,t,g,rms,request=None):
        g=np.asarray(g,dtype='f')
        if (g.shape!=(3,) or not np.isfinite(g).all() or not np.isfinite([t,rms]).all() or rms<0
            or self.last is not None and not .04<=t-self.last<=.16):
            self.reset()
            return dict(state='reset',reason='sample')
        i=self.counter
        self.counter+=1
        self.last=t
        self.history.append(g.copy())
        if self.pending and i>=self.pending[0]:
            start,mu,values=self.pending
            values.append(rms)
            if len(values)==self.profile.blocks:
                self.cal.observe(mu,float(np.sqrt(np.mean(np.square(values)))))
                self.pending=None
        if request is None:request=i%50==19
        if request:
            if len(self.history)<20:return dict(state='warming')
            if self.slot is not None or self.pending:return dict(state='busy')
            self.slot=0
            self.fault=False
        if self.slot is None:return dict(state='idle')
        row=self.evaluate(np.asarray(self.history),self.slot)
        self.fault|=row['fallback']
        if row['state']=='selected':
            self.slot=None
            if self.fault:row.update(decision='temkinli',reason='model_fault',fallback=True)
            else:self.pending=(i+2,row['estimate'],[])
        else:self.slot+=1
        return row
