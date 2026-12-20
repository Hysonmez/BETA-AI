"""STABIL 1.10. All three paths decide the original t+2 target once.

Feed a continuous stream of completed 100 ms blocks. Six-axis rows are
[gyro XYZ deg/s, acceleration XYZ m/s²] at nominal 100 Hz. No actuation.
"""
from collections import deque
import numpy as np
from .fast19 import FastTeam, FastDelivery
from .stream18 import Delivery as Stream
from .fusion19 import LIMIT,forecast
from .team19 import rule
from .refine110 import Predictor
from .fusion110 import Forecast

EXTRA=('route110','veto','median','end_rms','decline','six_used','six_mu',
       'six_upper','six_prob','watch','old_scale','old_bound')

def validate(a,n):
    x=np.asarray(a,dtype='d')
    if (x.shape!=(n,6) or not np.isfinite(x).all() or np.max(abs(x[:,:3]))>1000
            or np.max(abs(x[:,3:]))>200):
        raise ValueError('invalid six-axis packet')
    return x

def decay(x):
    b=np.sqrt(np.square(x[:,:3]).sum(1).reshape(20,10).mean(1))
    m=float(np.median(b))
    return m,float(b[-1]),float(b[-2]),bool(m>=2*LIMIT and np.all(np.diff(b[-4:])<0))

def extend(row,six,net):
    """A watch has no authority. Three matching estimates, observed damping
    and the new six-axis upper bound are required for any extra early offer.
    """
    if row['decision']=='oner' or row['veto']:return
    if row['wave']>LIMIT or row['hf_mu']>LIMIT or row['hf_prob']<.5:return
    m,last,previous,falling=decay(six)
    row.update(median=m,end_rms=last,decline=int(falling))
    if not falling:return
    z=net.infer(six)
    row.update(six_used=1,six_mu=z['mu'],six_upper=z['upper'],six_prob=z['prob'])
    if z['prob']<.5 or z['mu']>LIMIT:return
    # Only the first downward crossing can add an offer.
    if previous<=LIMIT or last>LIMIT or z['upper']>LIMIT:
        row['watch']=1
        return
    row.update(decision='oner',model='decay',reason=7,estimate=z['mu'],upper=z['upper'])

def blocks(row,point,high):
    """The previous risk score remains diagnostic. Errors enter only on finish."""
    margin=max(.025+.05*point,high-point)
    bound=row['mix']+row['q']*margin
    ok=bound<=LIMIT and not row['veto']
    row.update(scale=margin,upper=bound,estimate=row['mix'],model='wave_margin',
               reason=(1 if row['base_yes'] else 6) if ok else
                      (3 if row['veto'] else 4 if row['mix']>LIMIT else 5),
               decision='oner' if ok else 'temkinli')

class Team(FastTeam):
    def __init__(self,*,optimized=True):
        super().__init__()
        self.fast_margin=Forecast() if optimized else None
        self.six_net=Predictor()

    def reset(self):
        super().reset()
        self.six=None
        self.path=None

    def _run(self,history,slot,raw):
        if slot==0:
            if self.active:raise RuntimeError('outcomes pending')
            self.index=0
            self.active=True
            self.event=None
            self.sparse=len(self.recent)>=12 and 4*sum(self.recent)<len(self.recent)
        if not self.active or slot!=self.index or not 0<=slot<=8:
            raise ValueError('invalid sequence')
        self.index+=1
        self.clock.begin(history)
        event=self.timing.step(history,slot)
        self.decisions=[*self.timing.decisions,self.event]
        if self.event is not None:
            return dict(state='shadow',decision='temkinli',slot=slot)
        if event['state']!='selected':
            return dict(state='wait',decision='bekle',slot=slot)
        # Use the current ONNX predictions even for experts that stopped earlier.
        z=np.stack(self.clock.current[:2],axis=1)
        g=np.asarray(history)[None]
        if self.fast_margin is not None:
            pred=self.fast_margin(g,z)
        else:
            pred=forecast(self.params,g,z)[0]
        if not np.isfinite(pred).all():raise ValueError('invalid margin')
        m,r,s,w0,w1,w2,learned,tail,phy=map(float,pred)
        q=self.cfg['q']*self.unc.factor()
        base=event['decision']=='oner'
        wave=float(z[0,0,0])
        high=self.hf.infer(raw) if raw is not None else None
        yes,reason=rule(base,m,r,s,q,self.cfg['risk'],wave,high,self.sparse)
        h=high or dict(prob=0.,mu=0.,upper=0.)
        estimate,upper=(h['mu'],h['upper']) if high is not None and reason not in (1,6) else (m,m+q*s)
        row=dict(slot=slot,state='selected',decision='oner' if yes else 'temkinli',fallback=False,
                 estimate=float(estimate),upper=float(upper),reason=reason,
                 model='hf' if high is not None else 'fusion',timing=self.timing.route['model'],
                 base_yes=int(base),base_mu=float(event.get('estimate',wave)),
                 base_upper=float(event.get('upper',z[0,0,21])),risk=r,scale=s,q=q,
                 weights=[w0,w1,w2],mix=m,hf=int(high is not None),hf_prob=h['prob'],
                 hf_mu=h['mu'],hf_upper=h['upper'],past=len(self.unc.res),
                 earlier=0,sparse=int(self.sparse),physical=phy,wave=wave,residual=learned,
                 strong=int(high is not None and high['offer'] and high['upper']<=LIMIT))
        self.event=self.decisions[-1]=row
        return row

    def step(self,history,slot,raw=None,six=None):
        try:
            if raw is None:raw=self.raw
            if six is None:six=self.six
            path=6 if six is not None else 3 if raw is not None else 0
            if self.path is not None and self.path!=path:
                raise ValueError('stream changed without reset')
            self.path=path
            if six is not None:
                six=validate(six,200)
                gyro=six[-80:,:3]
                if raw is not None and not np.array_equal(gyro,raw):
                    raise ValueError('six-axis and gyro mismatch')
                raw=gyro
            row=self._run(history,slot,raw)
            if row['state']!='selected':return row
            row.update(dict.fromkeys(EXTRA,0))
            row.update(route110=path,veto=int(self.timing.veto),old_scale=row['scale'],
                       old_bound=row['upper'])
            if path==0:
                z=self.clock.current[0][0]
                blocks(row,float(z[0]),float(z[21]))
            elif path==6:
                aligned=six[:,:3].reshape(20,10,3).mean(1)
                if (abs(aligned-history) > 3.e-5+2.e-5*abs(history)).any():
                    raise ValueError('unaligned block history')
                extend(row,six,self.six_net)
            return dict(row)
        except Exception:
            self.reset()
            raise
        finally:
            self.clock.current=None

class Delivery(FastDelivery):
    """Use one input type until reset. Call take() immediately on a positive."""
    def __init__(self,**kw):
        Stream.__init__(self,team=Team(),**kw)
    def reset(self):
        super().reset()
        self.imu=deque(maxlen=20)
        self.kind=None
    def push_samples(self,seq,end_ns,raw,request=None):
        if self.kind==6:return self._reset('mixed')
        self.kind=3
        return super().push_samples(seq,end_ns,raw,request)
    def push_imu(self,seq,end_ns,raw,request=None):
        if self.kind==3 or self.mode=='blocks':return self._reset('mixed')
        try:x=validate(raw,10).copy()
        except (ValueError,TypeError,OverflowError):return self._reset('samples')
        self.kind=6
        self.imu.append(x)
        if len(self.imu)==20:self.team.six=np.concatenate(self.imu)
        return super().push_samples(seq,end_ns,x[:,:3],request)
