"""V1.7 time selection and delayed risk feedback. Single producer, never actuates."""
from collections import deque
from dataclasses import dataclass
import hashlib,json,math
import time
import numpy as np
from .input17 import encode
from .predict09 import session
from .stop16 import Planner as Previous,ROOT,Profile,LIMIT
from .guard16 import GuardedPlanner as Guard
DOC=ROOT/'docs/v17'
CONFIG=ROOT/'model/v17/choice.json'
SEEDS=(1711,1712,1713)

@dataclass(frozen=True)
class Settings:
    seeds: tuple=SEEDS
    q: float=1.
    bias: float=0.
    weight: float=.5
    adaptive: bool=True
    cap: int=8
    def __post_init__(self):
        if self.cap!=8 or not .25<=self.q<=3.5 or not -.1<=self.bias<=.1 or not 0<=self.weight<=1:
            raise ValueError("invalid decision settings")
        if not self.seeds or any(i not in SEEDS+(1700,) for i in self.seeds):raise ValueError("invalid seeds")
    @classmethod
    def load(cls):
        d=json.loads(CONFIG.read_text())
        d['seeds']=tuple(d['seeds'])
        return cls(**d)

class Network:
    def __init__(self,seeds=SEEDS):
        self.seeds=tuple(seeds)
        self.models=[]
        for i in seeds:
            f=f'v17/wave-{i}.onnx'
            meta=json.loads((DOC/f'fit-{i}.json').read_text())
            if hashlib.sha256((ROOT/'model'/f).read_bytes()).hexdigest()!=meta['onnx']['sha256']:
                raise ValueError("corrupt weights")
            self.models.append(session(f))

    def infer(self,g):
        x,s=encode(g)
        raw=np.array([net.run(None,{'x':x})[0] for net in self.models],dtype='d')
        if raw.shape!=(len(self.models),len(x),42) or not np.isfinite(raw).all():
            raise ValueError('invalid network output')
        # Pack into the existing 31-value guard interface. Blend a local 90th
        # percentile with interpolation from both adjacent tails; keep dimensions.
        z=raw.mean(0)
        v=np.expm1(z[:,:10].clip(0,6))*s
        p=1/(1+np.exp(-z[:,10:11].clip(-24,24)))
        tails=np.expm1(z[:,39:42].clip(0,6))*s
        upper=.75*tails[:,1]+.25*(tails[:,0]+tails[:,2])/2
        return np.concatenate([v,z[:,20:30],p,upper[:,None],z[:,30:39]],1)

def advantage(z,left,weight):
    if not left:return np.zeros(len(z))
    rank=.12*(z[:,11:11+left].max(1)-z[:,10])
    return (1-weight)*rank+weight*z[:,21+left]

class Calibration:
    """A recent local tail estimate plus feedback on actual accepted recommendations."""
    def __init__(self,cfg):
        self.cfg=cfg
        self.res=deque(maxlen=40)
        self.pending=None
        self.debt=0.
    def margin_factor(self):
        if not self.cfg.adaptive:return self.cfg.q
        n=len(self.res)
        adj=1.
        if n>=10:
            empirical=sorted(self.res)[min(n,math.ceil(.90*(n+1)))-1]
            # Damp small-sample changes, protect against tiny scales and outliers.
            adj=(24+n*min(2.5,max(.4,empirical)))/(n+24)
        return self.cfg.q*adj*(1+max(-.20,.30*self.debt))
    def commit(self,mu,scale,yes):
        if self.pending is not None:raise ValueError('feedback pending')
        self.pending=(mu,scale,yes)
    def observe(self,mu,value):
        if self.pending is None or self.pending[0]!=mu:raise ValueError('unmatched target')
        if not math.isfinite(value) or value<0:raise ValueError('invalid observation')
        _,scale,yes=self.pending
        self.res.append((value-mu)/scale)
        self.debt=max(-1.,min(2.,.98*self.debt+((float(value>LIMIT)-.03) if yes else 0.)))
        self.pending=None

class Planner(Previous):
    def __init__(self,cfg=None,net=None):
        self.cfg=cfg or Settings.load()
        self.net=net or Network(self.cfg.seeds)
        if self.cfg.seeds!=self.net.seeds:raise ValueError('weights')
        self.name='standard'
        self.profile=Profile(1,self.cfg.cap,LIMIT)
        self.reset()
    def reset(self):
        self.cal=Calibration(self.cfg)
        self.pending=self.slot=self.last=None
        self.counter=0
        self.history=deque(maxlen=20)
        self.fault=False
    def evaluate(self,g,j):
        if not 0<=j<=self.cfg.cap:raise ValueError('slot')
        try:
            z=self.net.infer(np.asarray(g)[None])[0]
        except Exception:
            self.fault=True
            return dict(state='selected',decision='temkinli',slot=j,fallback=True,reason='inference_fault')
        return self.decide(z,j)
    def decide(self,z,j):
        if not 0<=j<=8 or z.shape!=(31,) or not np.isfinite(z).all() or np.min(z[:10])<0:
            raise ValueError('invalid score')
        left=self.cfg.cap-j
        gain=float(advantage(z[None],left,self.cfg.weight)[0])
        selected=not left or gain<=self.cfg.bias
        mu=float(z[0])
        scale=max(.025+.05*mu,float(z[21])-mu)
        q=self.cal.margin_factor()
        upper=mu+q*scale
        yes=upper<=LIMIT and not self.fault
        if selected and not self.fault:self.cal.commit(mu,scale,yes)
        return dict(state='selected' if selected else 'wait',slot=j,profile=self.name,estimate=mu,
                    upper=upper,q=q,scale=scale,margin=scale*q,advantage=gain,probability=float(z[20]),
                    decision=('oner' if yes else 'temkinli') if selected else 'bekle',
                    forecast=z[:left+1].tolist(),past=len(self.cal.res),debt=self.cal.debt,
                    reason='reserve' if not left else 'measure' if selected else 'wait',fallback=self.fault)

class GuardedPlanner(Guard):
    def __init__(self,*,clock_ns=time.monotonic_ns,net=None,cfg=None):
        self._core=Planner(cfg=cfg,net=net)
        self._clock=clock_ns
        self.reset()
