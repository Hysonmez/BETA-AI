"""Development-only shadow policy. Immutable primary decisions. No actuator."""
from collections import deque
import numpy as np
from .mission10 import Planner
from .quality11 import LIMIT

GRID=np.array([0.,.25,.5,.75,1.,1.25,1.5,2.])
BASE=4
METHODS=('gru','first_safe','cold','transfer','last_gyro')

def pick(stats):
    """History of closed requests. Each entry is [variant, approvals / mistakes]."""
    if len(stats)<10:
        return BASE
    n,wrong=np.sum(stats,axis=0).T
    feasible=np.flatnonzero((n>=10)&(100*wrong<=3*n))
    return int(max(feasible,key=lambda j:(n[j]-wrong[j],j),default=BASE))

class Shadow:
    """Exactly ten causal step calls and one subsequent settlement per request.
    A refusal has no selection time. GRU's choice remains a separate diagnostic.
    """
    def __init__(self,model,seed=BASE):
        if type(seed)!=int or seed not in range(len(GRID)):
            raise ValueError('invalid seed')
        self.primary=Planner(model)
        self.startup=seed
        self.history=deque(maxlen=40)
        self.reset()

    def reset(self):
        self.primary.reset()
        self.history.clear()
        self.slot=None
        self.choice={}
        self.base=None

    def begin(self):
        if self.slot is not None:
            raise RuntimeError('previous request not closed')
        self.slot=0
        self.choice={}
        self.factor=pick(self.history)
        self.foreign=self.startup if len(self.history)<10 else self.factor
        self.first=np.full(len(GRID),-1,int)
        self.base=None

    def step(self,history):
        if self.slot is None or self.slot>=10:
            raise RuntimeError('wrong step')
        j=self.slot
        g=np.asarray(history,'f')
        if g.shape!=(20,3) or not np.isfinite(g).all():
            self.reset()
            raise ValueError('invalid history')
        r=self.primary.evaluate(g,j)
        if r['fallback']:
            self.reset()
            raise RuntimeError('model fault')
        if self.base is None and r['state']=='selected':
            self.base=r
            if r['decision']=='oner':
                self.choice['gru']=j
        eligible=r['estimate']+GRID*r['margin']<=LIMIT
        self.first[eligible&(self.first<0)]=j
        for name,k in [('first_safe',BASE),('cold',self.factor),('transfer',self.foreign)]:
            if self.first[k]==j:
                self.choice[name]=j
        if np.linalg.norm(g[-1])<=LIMIT:
            self.choice.setdefault('last_gyro',j)
        self.slot+=1
        return tuple(name for name,s in self.choice.items() if s==j)

    def close(self,outcomes):
        if self.slot!=10 or self.base is None:
            raise RuntimeError('incomplete request')
        y=np.asarray(outcomes,float)
        if y.shape!=(10,) or not np.isfinite(y).all() or np.any(y<0):
            self.reset()
            raise ValueError('invalid outcome')
        # Counterfactual choices were locked step by step, before the labels arrived.
        hit=self.first>=0
        bad=hit&(y[np.maximum(self.first,0)]>LIMIT)
        stats=np.column_stack((hit,bad)).astype(int)
        self.history.append(stats)
        r=self.base
        self.primary.cal.pending_scale=r['dynamics']
        self.primary.cal.observe(r['estimate'],y[r['slot']])
        self.slot=None
        return stats
