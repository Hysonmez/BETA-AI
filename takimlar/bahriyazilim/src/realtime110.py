"""Same slots and approvals as Team, without blocking on unused calibration.

At a fixed slot, risk can only affect a high-frequency decision when common
is true AND corroborated is false. In all other cases, delay the calibration
forecast until settlement, evaluated from copies made before release.
"""
import numpy as np
from .upgrade110 import Team,LIMIT,Delivery as Serial
from .team19 import rule
from .stream18 import Delivery as Stream
from .dispatch110 import Slot
from concurrent.futures import ThreadPoolExecutor

class Realtime(Team):
    def reset(self):
        self.snapshot=None
        super().reset()

    def _run(self,history,slot,raw):
        if raw is None:return super()._run(history,slot,raw)
        if slot==0:
            if self.active:raise RuntimeError('outcomes pending')
            self.index=0
            self.active=True
            self.event=None
            self.sparse=len(self.recent)>=12 and 4*sum(self.recent)<len(self.recent)
        if not self.active or slot!=self.index or not 0<=slot<=8:raise ValueError('sequence')
        self.index+=1
        self.clock.begin(history)
        event=self.timing.step(history,slot)
        self.decisions=[*self.timing.decisions,self.event]
        if self.event is not None:return dict(state='shadow',decision='temkinli',slot=slot)
        if event['state']!='selected':return dict(state='wait',decision='bekle',slot=slot)
        z=np.stack(self.clock.current[:2],axis=1)
        h=self.hf.infer(raw)
        wave=float(z[0,0,0])
        base=event['decision']=='oner'
        # Two extremal cases prove the decision is independent of the margin.
        low=rule(base,0.,0.,0.,1.,self.cfg['risk'],wave,h,self.sparse)
        high=rule(base,2.,1.,1.,1.,self.cfg['risk'],wave,h,self.sparse)
        g=np.array(history,copy=True)[None]
        mu,upper=h['mu'],h['upper']
        if low==high:
            self.snapshot=(g,z)
            m=s=None
            yes,reason=low
        else:
            m,r,s=map(float,self.fast_margin(g,z)[:3])
            q=self.cfg['q']*self.unc.factor()
            yes,reason=rule(base,m,r,s,q,self.cfg['risk'],wave,h,self.sparse)
            if reason in (1,6):mu,upper=m,m+q*s
        row=dict(slot=slot,state='selected',decision='oner' if yes else 'temkinli',fallback=False,
                 estimate=mu,upper=upper,reason=reason,model='hf' if reason not in (1,6) else 'fusion',
                 base_upper=float(event.get('upper',z[0,0,21])),scale=s,mix=m,
                 hf_mu=h['mu'],hf_prob=h['prob'],wave=wave)
        self.event=self.decisions[-1]=row
        return row

    def finish(self,values,delays):
        if self.snapshot is not None:
            p=self.fast_margin(*self.snapshot)
            self.event.update(mix=float(p[0]),scale=float(p[2]))
            self.snapshot=None
        super().finish(values,delays)

class Delivery(Serial):
    """Single caller. Use as a context manager. No concurrent sensor access."""
    def __init__(self,**kw):
        Stream.__init__(self,team=Realtime(),**kw)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='stabil')
        self.pool.submit(bool,True).result()
        self.slot=Slot(self.team.six_net,self.pool)
        self.team.six_net=self.slot
        self.closed=False

    def _step(self,seq,end_ns,rms,want,now):
        if self.closed:raise RuntimeError('closed')
        x=self.team.six
        if (x is not None and rms<=LIMIT and
            (want or self._request is not None and self.team.event is None)):
            v=x[-20:-10,:3]
            if (v*v).sum()>10*LIMIT**2:self.slot.start(x)
        try:
            row=super()._step(seq,end_ns,rms,want,now)
            self.slot.finish()
            return row
        except Exception:
            self.reset()
            raise
        finally:self.slot.finish()

    def close(self):
        self.closed=True
        self.reset()
        self.pool.shutdown(wait=True,cancel_futures=True)
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
