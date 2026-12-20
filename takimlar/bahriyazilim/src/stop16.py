"""V1.6. A causal measurement-time policy. No actuator or network access."""
from collections import deque
from dataclasses import dataclass
import hashlib,json,math
import numpy as np
from .task import ROOT
from .input16 import encode
from .predict09 import session
from .mission09 import Planner as Stream, Profile

LIMIT=1.5
CONFIG=ROOT/'model/v16/decision.json'
MODES=('speed','rank','stop','blend')
SEEDS=(1601,1602,1603)

@dataclass(frozen=True)
class Settings:
    seed: int
    mode: str
    cap: int=8
    wait_bias: float=0.
    q: float=1.
    adaptive: bool=True

    def __post_init__(self):
        if self.mode not in MODES or self.seed not in SEEDS or self.cap not in (8,9):
            raise ValueError("unregistered policy")
        if not (-.1<=self.wait_bias<=.1 and .0<=self.q<=20):
            raise ValueError("invalid parameters")

    @classmethod
    def load(cls):
        return cls(**json.loads(CONFIG.read_text())['settings'])

class Network:
    def __init__(self,seed):
        if seed not in SEEDS:raise ValueError("seed")
        self.seed=seed
        filename=f'v16/stop-{seed}.onnx'
        info=json.loads((ROOT/f'docs/v16/fit-{seed}.json').read_text())
        if hashlib.sha256((ROOT/'model'/filename).read_bytes()).hexdigest()!=info['onnx']['sha256']:
            raise ValueError("weight integrity")
        self.engine=session(filename)

    def infer(self,g):
        x,s=encode(g)
        raw=self.engine.run(None,{'x':x})[0]
        if raw.shape!=(len(x),31) or not np.isfinite(raw).all():
            raise RuntimeError("invalid output")
        # Threshold decisions use float64 after the single-precision ONNX inference.
        z=raw.astype(np.float64)
        z[:,:10]=np.expm1(z[:,:10].clip(0,5))*s
        z[:,20]=1/(1+np.exp(-z[:,20].clip(-30,30)))
        z[:,21]=np.expm1(z[:,21].clip(0,5))*s[:,0]
        return z

def advantage(z,left,mode):
    """Positive means that waiting one block has lower predicted cost."""
    if left==0:return np.zeros(len(z))
    if not 1<=left<=9:raise ValueError("horizon")
    if mode=='stop':return z[:,21+left]
    if mode=='speed':return np.log1p(z[:,0])-np.log1p(z[:,1:1+left].min(1))
    rank=.145*(z[:,11:11+left].max(1)-z[:,10])
    if mode=='rank':return rank
    if mode=='blend':return .6*z[:,21+left]+.4*rank
    raise ValueError("mode")

def local_scale(z):
    # Both heads forecast the first target. The lower limit prevents unstable
    # updates on stationary hardware. Scale is fixed before the target arrives.
    return np.maximum(.04+.10*z[...,0],z[...,21]-z[...,0])

class Vessel:
    """Shrink a local one-sided residual quantile toward the calibration prior."""
    def __init__(self,cfg):
        self.cfg=cfg
        self.res=deque(maxlen=40)
        self.pending=None

    def inspect(self,z):
        mu=float(z[0])
        scale=float(local_scale(z))
        if not np.isfinite([mu,scale]).all() or mu<0 or scale<=0:raise ValueError('scale')
        q=self.cfg.q
        n=len(self.res)
        if n>=10 and self.cfg.adaptive:
            rank=min(n,math.ceil(.90*(n+1)))
            rq=max(0.,sorted(self.res)[rank-1])
            q=(12*q+n*rq)/(n+12)
        return mu+q*scale,scale,q

    def commit(self,mu,scale):
        if self.pending is not None:raise RuntimeError("observation still due")
        self.pending=(mu,scale)

    def observe(self,mu,value):
        if self.pending is None or self.pending[0]!=mu:
            raise ValueError('unexpected feedback')
        if not math.isfinite(value) or value<0:raise ValueError('observation')
        self.res.append((value-mu)/self.pending[1])
        self.pending=None

class Planner(Stream):
    """Inherit the V1.4 single-request state machine and delayed t+2 feedback."""
    def __init__(self,cfg=None,net=None):
        self.cfg=cfg or Settings.load()
        self.net=net or Network(self.cfg.seed)
        if self.net.seed!=self.cfg.seed:raise ValueError("seed mismatch")
        self.name='standard'
        self.profile=Profile(1,self.cfg.cap,LIMIT)
        self.reset()

    def reset(self):
        self.cal=Vessel(self.cfg)
        self.pending=self.slot=self.last=None
        self.counter=0
        self.history=deque(maxlen=20)
        self.fault=False

    def evaluate(self,g,j):
        if not 0<=j<=self.cfg.cap:raise ValueError('slot')
        try:
            z=self.net.infer(np.asarray(g)[None])[0]
        except (RuntimeError,ValueError,FloatingPointError):
            # Never authorize a measurement on invalid inference.
            self.fault=True
            return dict(state='selected',decision='temkinli',slot=j,fallback=True,reason='inference_fault')
        return self.decide(z,j)

    def decide(self,z,j):
        if not 0<=j<=self.cfg.cap or z.shape!=(31,) or not np.isfinite(z).all():
            raise ValueError('decision')
        left=self.cfg.cap-j
        gain=float(advantage(z[None],left,self.cfg.mode)[0])
        select=not left or gain<=self.cfg.wait_bias
        upper,scale,q=self.cal.inspect(z)
        mu=float(z[0])
        if select and not self.fault:self.cal.commit(mu,scale)
        return dict(state='selected' if select else 'wait',slot=j,profile=self.name,
                    decision=('oner' if upper<=LIMIT and not self.fault else 'temkinli') if select else 'bekle',
                    estimate=mu,upper=upper,margin=q*scale,q=q,scale=scale,probability=float(z[20]),
                    forecast=z[:left+1].tolist(),advantage=gain,past=len(self.cal.res),
                    reason='reserve' if not left else 'measure' if select else 'wait',
                    fallback=bool(self.fault))
