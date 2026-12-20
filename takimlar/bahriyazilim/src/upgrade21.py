"""V2.1. Frozen V2.0 in shadow, a separate causal permission, passive timestamp unchanged."""
import numpy as np
from math import isfinite
from . import upgrade20 as old
from .adapt21 import LIMIT,MIN_SUPPORT,Memory,Probe
from .stream18 import Delivery as Stream

class Tap:
    def __init__(self,detector):
        self.detector=detector
        self.last=None

    def infer(self,x):
        self.last=self.detector.infer(x)
        return dict(self.last)

class Team:
    """First five targets belong to V2.0. Then probes and the actual V2.1 target."""
    def __init__(self,*,adapt=True,cautious=False):
        self.shadow=old.Team()
        self.models=self.shadow.models
        self.tap=Tap(self.shadow.detector)
        self.shadow.detector=self.tap
        self.memory=Memory(self.tap.detector.pad)
        self.adapt=adapt
        self.cautious=cautious
        self.reset()

    def reset(self):
        self.shadow.reset()
        self.memory.reset()
        self.tap.last=None
        self.index=0
        self.path=None
        self.raw=self.six=None
        self.active=False
        self._clear()

    def _clear(self):
        self.probes=[]
        self.records=[]
        self.snapshot=None
        self.decisions=[None]*6
        self.last=None
        self.event=None

    def step(self,history,slot,raw=None,six=None):
        try:
            return self._step(history,slot,self.raw if raw is None else raw,
                              self.six if six is None else six)
        except Exception as exc:
            self.reset()
            raise ValueError('bad stream or inference') from exc

    def _step(self,g,j,raw,x):
        path=6 if x is not None else 3 if raw is not None else 0
        if self.path is not None and path!=self.path:raise ValueError('stream change')
        self.path=path
        if j==0:
            if self.active:raise ValueError('unsettled')
            self._clear()
            self.active=True
            self.index=0
            self.snapshot=tuple(self.memory.snapshot(r,self.adapt) for r in (False,True))
        if not self.active or j!=self.index or j not in range(9) or all(self.decisions):
            raise ValueError('out of order')
        self.index+=1
        if path==6:
            x=old.validate(x,200)
            if (np.shape(g)!=(20,3) or not np.allclose(g,x[:,:3].reshape(20,10,3).mean(1),
                    rtol=2.e-5,atol=3.e-5) or (raw is not None and not np.array_equal(raw,x[-80:,:3]))
                    or (self.last is not None and not np.array_equal(self.last,x[:-10]))):
                raise ValueError('misaligned history')
            self.last=x[10:].copy()
        self.tap.last=None
        v20=None
        if not j or not all(self.shadow.decisions):
            v20=self.shadow.step(g,j,raw,x)
        current=v20 if v20 and v20['state']=='selected' else None
        pending=self.event is None
        chosen=None
        if pending:
            if path!=6:
                chosen=current
            else:
                chosen=self._review(x,j,current)
        if chosen is not None:
            lo,hi=chosen['estimate'],chosen['upper']
            if (not isfinite(lo) or not isfinite(hi) or min(lo,hi)<0 or
                (chosen['decision']=='oner' and not lo<=hi<=LIMIT)):raise ValueError('unsafe estimate')
            self.event=dict(chosen,source21=chosen.get('source21','v20'),
                            closed_requests=self.memory.count,probe_count=len(self.probes))
            result=dict(self.event)
        else:
            result=dict(slot=j,state='wait' if pending else 'shadow',
                        decision='bekle' if pending else 'temkinli')
        if v20 is not None and 'passive_slot' in v20:result['passive_slot']=j
        self.decisions=[*self.shadow.decisions,*self.records,self.event]
        return result

    def _review(self,x,j,current):
        b=np.sqrt((x[:,:3]**2).sum(1).reshape(20,10).mean(1))
        typical=float(np.median(b))
        rough=typical>=3.
        snap=self.snapshot[int(rough)]
        # An existing V1.10 permission has priority over the new search.
        direct=current and current['decision']=='oner' and current['source20']=='v110'
        allow=False
        if b[-1]<=(6. if rough else 3.):
            d=self.tap.last if self.tap.last is not None else self.tap.infer(x)
            mu,p=d['estimate'],d['score']
            if not (isfinite(mu) and mu>=0 and 0<=p<=1):raise ValueError('invalid forecast')
            val,upper,score=snap.apply(mu,p,typical)
            self.probes.append(Probe(j,rough,typical,mu,p,val,score,upper,snap.n))
            self.records.append(dict(slot=j,estimate=mu,upper=d['upper'],decision='temkinli'))
            if rough:
                allow=score>=self.tap.detector.cut and upper<=LIMIT
            else:
                # Extra mild-water opportunities only after the old planner
                # refused, recent observed calm, and sufficient calibration.
                anchor=self.shadow.decisions[3]
                allow=(snap.n>=MIN_SUPPORT and anchor is not None and anchor['decision']!='oner'
                       and b[-1]<=LIMIT and b[-2]<=1.8 and score>=.90 and upper<=LIMIT)
            if self.cautious and not rough:
                allow=(allow and score>=.97 and min(d['net_p'],d['hf_p'],d['six_p'])>=.90)
            if snap.caution:allow=allow and score>=.90 and b[-1]<=LIMIT
        if direct:return current
        if allow:
            return dict(state='selected',slot=j,decision='oner',fallback=False,reason=21,
                model='vessel',source20='transition',source21='rough' if rough else 'mild',
                estimate=val,upper=upper,score=score,unadjusted=mu,unadjusted_p=p,
                bias_log=snap.bias,spread=snap.spread,support=snap.n,
                typical=snap.typical,transition_calls=len(self.probes))
        if j==8:
            if current and current['decision']!='oner':return current
            z=self.shadow.base.six_net.infer(x)
            return dict(state='selected',slot=j,decision='temkinli',fallback=True,reason=22,
                        model='expired',source20='expired',source21='expired',estimate=z['mu'],
                        upper=z['upper'],transition_calls=len(self.probes))
        if current and current['decision']!='oner' and self.snapshot[0].n<MIN_SUPPORT:
            return current
        return None

    def finish(self,values,delays):
        try:
            a=np.asarray([values,delays],float)
            if (not self.active or not all(self.decisions) or a.shape!=(2,len(self.decisions))
                or not np.isfinite(a).all() or np.min(a)<0):raise ValueError('missing observations')
            known={}
            for row,pair in zip(self.decisions,a.T):
                slot=row['slot']
                if slot in known and not np.array_equal(pair,known[slot]):
                    raise ValueError('same target, different outcomes')
                known[slot]=pair
            self.shadow.finish(a[0,:5],a[1,:5])
            self.memory.settle(self.probes,a[0,5:-1],a[1,5:-1],self.snapshot)
            self.active=False
        except Exception:
            self.reset()
            raise

class Delivery(old.Delivery):
    """Call reset() on vessel change. A gap also drops all learned corrections."""
    def __init__(self,*,adapt=True,cautious=False,**kw):
        Stream.__init__(self,team=Team(adapt=adapt,cautious=cautious),**kw)

    def change_vessel(self):
        self.reset()

    def calibration(self):
        m=self.team.memory
        return dict(closed=m.count,mild=vars(m.snapshot(False,self.team.adapt)),
                    rough=vars(m.snapshot(True,self.team.adapt)))
