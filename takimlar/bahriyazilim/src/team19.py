"""STABIL V1.9. One final decision, followed by optional shadow computation.
Raw mode is set by the caller for a complete stream, never by a vessel name.
"""
import json
from collections import deque
import numpy as np
from .ensemble18 import Team as Timing
from .stream18 import Delivery as Stream
from .fusion19 import forecast,load_weights,Uncertainty,LIMIT,CONF
from .hf19 import Predictor

class Tap:
    """Reuse the current step only. An older selection is never extrapolated."""
    def __init__(self,net):
        self.net=net
        self.z=None
    def infer(self,g):
        self.z=self.net.infer(g)
        return self.z

def rule(base,mu,risk,scale,q,limit,wave,raw,sparse):
    """Two contemporaneous estimates must agree. Never wait for confirmation."""
    bound=mu+q*scale
    if raw is not None:
        # Anchor to the causal timing decision. A high probability by itself
        # cannot pre-empt a lower-motion target or authorize a measurement.
        common=raw['prob']>=.90 and wave<=LIMIT
        corroborated=raw['upper']<=LIMIT and (not sparse or base or raw['offer'])
        if common and corroborated:return True,2
        if common and risk<=limit and bound<=LIMIT:return True,1 if base else 6
        if base or common:return False,3
        return False,4 if raw['mu']>LIMIT else 5
    if risk>limit:return False,3
    if mu>LIMIT:return False,4
    if bound>LIMIT:return False,5
    return True,1 if base else 6

class Team:
    def __init__(self,mode='full'):
        if mode not in ('full','blocks','static','no_risk','no_mix','no_physics','strict_hf'):
            raise ValueError('unknown configuration')
        self.mode=mode
        self.timing=Timing()
        self.models=self.timing.models
        self.taps=[Tap(m.net) for m in self.models[:2]]
        for model,tap in zip(self.models,self.taps):model.net=tap
        self.params=load_weights()
        self.cfg=json.loads(CONF.read_text())
        if not (.5<=self.cfg['q']<=2 and 0<self.cfg['risk']<1):raise ValueError('policy')
        self.hf=Predictor() if mode!='blocks' else None
        self.reset()

    def reset(self):
        self.timing.reset()
        self.unc=Uncertainty()
        self.recent=deque(maxlen=24)
        self.active=False
        self.raw=None
        self.decisions=[None]*4
        self.event=None
        self.index=0

    def step(self,history,slot,raw=None):
        if raw is None:raw=self.raw
        if self.mode=='blocks':raw=None
        if slot==0:
            if self.active:raise RuntimeError('outcomes pending')
            self.index=0
            self.active=True
            self.event=None
            self.with_hf=raw is not None
            self.sparse=len(self.recent)>=12 and 4*sum(self.recent)<len(self.recent)
        if not self.active or slot!=self.index or not 0<=slot<=8:
            raise ValueError('out of sequence')
        if self.with_hf!=(raw is not None):raise ValueError('signal path changed')
        self.index+=1
        for tap in self.taps:tap.z=None
        event=self.timing.step(history,slot)
        if self.event is not None:
            self.decisions=[*self.timing.decisions,self.event]
            return dict(state='shadow',decision='temkinli',slot=slot)
        ready=event['state']=='selected'
        self.decisions=[*self.timing.decisions,None]
        if not ready:
            return dict(state='wait',decision='bekle',slot=slot)
        high=self.hf.infer(raw) if self.with_hf else None
        strong=high is not None and high['offer'] and high['upper']<=LIMIT
        # Both forecasts always refer to the current candidate, even if the
        # corresponding standalone controller stopped before this slot.
        g=np.asarray(history)[None]
        z=np.stack([tap.z if tap.z is not None else tap.infer(g) for tap in self.taps],1)
        pred=forecast(self.params,g,z,physics=self.mode!='no_physics',mix=self.mode!='no_mix')[0]
        if not np.isfinite(pred).all():raise ValueError('model output')
        m,r,s,w0,w1,w2,learned,tail,phy=map(float,pred)
        q=self.cfg['q']*(1. if self.mode=='static' else self.unc.factor())
        if self.mode=='no_risk':r,s=0.,tail
        base=event['decision']=='oner'
        yes,reason=rule(base,m,r,s,q,self.cfg['risk'],float(z[0,0,0]),high,self.sparse)
        if self.mode=='strict_hf' and high is not None:
            yes,reason=(True,2) if strong else (False,0)
        if self.timing.veto and high is None:yes,reason=False,3
        h=high or dict(prob=0.,mu=0.,upper=0.)
        # Expose the values of the branch actually used for authorisation.
        estimate,upper=(h['mu'],h['upper']) if high is not None and reason not in (1,6) else (m,m+q*s)
        route=self.timing.route
        row=dict(slot=slot,state='selected',decision='oner' if yes else 'temkinli',fallback=False,
                 estimate=float(estimate),upper=float(upper),reason=reason,
                 model='hf' if high is not None else 'fusion',timing=route['model'],
                 base_yes=int(base),base_mu=float(event.get('estimate',z[0,0,0])),
                 base_upper=float(event.get('upper',z[0,0,21])),risk=r,scale=s,q=q,
                 weights=[w0,w1,w2],mix=m,hf=int(high is not None),hf_prob=h['prob'],
                 hf_mu=h['mu'],hf_upper=h['upper'],past=len(self.unc.res),
                 earlier=int(not ready),sparse=int(self.sparse),physical=phy,
                 wave=float(z[0,0,0]),residual=learned,strong=int(strong))
        self.event=row
        self.decisions[-1]=row
        return dict(row)

    def finish(self,values,delays):
        a=np.asarray([values,delays],dtype='d')
        if (not self.active or not all(self.decisions) or a.shape!=(2,4)
                or not np.isfinite(a).all() or a.min()<0):
            raise ValueError('incomplete feedback')
        self.timing.finish(values[:3],delays[:3])
        self.recent.append(self.event['base_upper']<=LIMIT)
        self.unc.observe(self.event['mix'],self.event['scale'],values[-1])
        self.active=False

class Delivery(Stream):
    """Pass push for block-only streams or push_samples for 100 Hz gyro.
    One contiguous producer. Mode switching without reset is a fault.
    """
    def __init__(self,**kw):
        super().__init__(team=Team(),**kw)
    def reset(self):
        super().reset()
        self.sensor=deque(maxlen=8)
        self.mode=None
    def push(self,seq,end_ns,gyro,rms,request=None):
        if self.mode=='hf':return self._reset('mixed')
        self.mode='blocks'
        return super().push(seq,end_ns,gyro,rms,request)
    def push_samples(self,seq,end_ns,raw,request=None):
        if self.mode=='blocks':return self._reset('mixed')
        self.mode='hf'
        try:a=np.array(raw,dtype='d',copy=True)
        except (TypeError,ValueError,OverflowError):return self._reset('samples')
        if a.shape!=(10,3) or not np.isfinite(a).all() or abs(a).max()>1000:
            return self._reset('samples')
        self.sensor.append(a)
        if len(self.sensor)==8:
            self.team.raw=np.concatenate(self.sensor)
            if not np.any(np.diff(self.team.raw,axis=0)):return self._reset('frozen')
        return super().push(seq,end_ns,a.mean(0),float(np.sqrt((a*a).sum()/10)),request)
