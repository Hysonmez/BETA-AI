"""V2.0. Parallel transient detection with a single irrevocable public decision.

The original four choices close in shadow, independently of an earlier or
later public selection. A negative timing decision in rough motion leaves
the search open. An unfilled request expires at slot eight without permission.
"""
import hashlib
import json
import numpy as np
from .refine110 import ROOT, session
from .upgrade110 import Team as Legacy, Delivery as PreviousDelivery, validate
from .stream18 import Delivery as Stream

FOLDER=ROOT/'model/v20'
LIMIT=1.5

def regime(a):
    rms=np.sqrt(np.square(a[:,:3]).sum(1).reshape(20,10).mean(1))
    return bool(np.median(rms)>=3.),float(rms[-1])

class Transition:
    def __init__(self,old,folder=FOLDER,profile='balanced'):
        if profile not in ('balanced','strict','without_new'):raise ValueError('profile')
        self.profile=profile
        self.old=old
        p=json.loads((folder/'policy.json').read_text())
        data=(folder/'transition.onnx').read_bytes()
        self.cut=p['cutoff']
        self.pad=p['pad']
        self.w=np.asarray(p['weights'],float)
        if (hashlib.sha256(data).hexdigest()!=p['sha256'] or self.w.shape!=(3,)
                or not np.all((self.w>=.2)&(self.w<=.6)) or abs(sum(self.w)-1)>1.e-7
                or not .03<=self.pad<=2 or (self.cut is not None and not .50<=self.cut<=.95)):
            raise ValueError('invalid transition model or operating point')
        self.net=session(data)

    def infer(self,x):
        m,width,p,spread=self.net.run(None,{'raw':np.ascontiguousarray(x[None],dtype='f')})[0][0].tolist()
        short=self.old.hf.infer(x[-80:,:3])
        six=self.old.six_net.infer(x)
        mu=np.array([m,short['mu'],six['mu']])
        prob=np.array([p,short['prob'],six['prob']])
        if (not np.all((mu>=0)&np.isfinite(mu)) or not np.all((prob>=-1.e-6)&(prob<=1.000001))
                or not 0<width<1.e4 or not 0<=spread<=1.000001):
            raise ValueError('invalid transition output')
        w=self.w
        if self.profile=='without_new':
            w=self.w.copy()
            w[0]=0.
            w/=w.sum()
        value=float(mu@w)
        confidence=float(prob.clip(0,1)@w)
        top=value+self.pad
        yes=self.cut is not None and confidence>=self.cut and top<=LIMIT
        if self.profile=='strict':
            yes=yes and confidence>=.75 and float(prob.min())>=.5
        return dict(estimate=value,upper=top,score=confidence,net_p=p,hf_p=short['prob'],
                    six_p=six['prob'],permit=yes)

class Team:
    """step receives only closed history. finish receives 4 shadow outcomes + 1 public."""
    def __init__(self,folder=FOLDER,*,profile='balanced'):
        self.base=Legacy()
        self.models=self.base.models
        self.detector=Transition(self.base,folder,profile)
        self.reset()

    def reset(self):
        self.base.reset()
        self.decisions=[None]*5
        self.active=False
        self.raw=self.six=None
        self.path=None
        self.last=None
        self.event=None
        self.search=False
        self.calls=0
        self.passive=None
        self.index=0

    def step(self,history,slot,raw=None,six=None):
        try:
            self.passive=None
            result=self._advance(history,slot,self.raw if raw is None else raw,
                                 self.six if six is None else six)
            if self.passive is not None:result['passive_slot']=self.passive
            return result
        except Exception as exc:
            self.reset()
            raise ValueError('invalid or missing closed history') from exc

    def _advance(self,h,j,raw,six):
        path=6 if six is not None else 3 if raw is not None else 0
        if self.path is not None and path!=self.path:raise ValueError('stream changed')
        self.path=path
        if j==0:
            if self.active:raise ValueError('pending feedback')
            self.index=0
            self.active=True
            self.last=self.event=None
            self.decisions=[None]*5
            self.search=False
            self.calls=0
        if not self.active or self.index!=j or j not in range(9) or all(self.decisions):
            raise ValueError('slot order')
        self.index+=1
        if path==6:
            x=validate(six,200)
            g=np.asarray(h)
            if (g.shape!=(20,3) or not np.isfinite(g).all() or
                not np.allclose(x[:,:3].reshape(20,10,3).mean(1),g,rtol=2.e-5,atol=3.e-5)
                or (raw is not None and not np.array_equal(raw,x[-80:,:3]))
                or (self.last is not None and not np.array_equal(self.last,x[:-10]))):
                raise ValueError('inconsistent six-axis history')
            self.last=x[10:].copy()
        base=None
        # The old sequence is complete as soon as all its experts close.
        if not j or not all(self.base.decisions):
            e=self.base.step(h,j,raw,six)
            if e['state']=='selected':
                base=e
                self.passive=j  # independent, passive IMU bookmark, never a permit
        self.decisions[:4]=self.base.decisions
        if self.event is not None:return dict(slot=j,state='shadow',decision='temkinli')
        if base is not None and (path!=6 or base['decision']=='oner'):
            return self._emit(base,'v110')
        if path==6:
            rough,last=regime(x)
            self.search |= rough
            if rough and last<=6:
                score=dict(self.detector.infer(x))
                self.calls+=1
                if score.pop('permit'):
                    return self._emit(dict(slot=j,state='selected',decision='oner',
                          reason=20,model='transition',fallback=False,**score),'transition')
        if base is not None and not self.search:return self._emit(base,'v110')
        if j==8:
            # Expiry is explicitly reported as abstention. No retroactive target.
            if base is not None:return self._emit(base,'v110')
            if path!=6 or not all(self.base.decisions):raise RuntimeError('no closing decision')
            value=self.base.six_net.infer(x)
            return self._emit(dict(slot=j,state='selected',decision='temkinli',reason=21,
                     model='expired',fallback=True,estimate=value['mu'],upper=value['upper']),'expired')
        return dict(slot=j,state='wait',decision='bekle')

    def _emit(self,row,source):
        self.event=dict(row,source20=source,transition_calls=self.calls)
        self.decisions[4]=self.event
        return dict(self.event)

    def finish(self,values,delays):
        a=np.asarray([values,delays],float)
        if (not self.active or not all(self.decisions) or a.shape!=(2,5)
            or not np.isfinite(a).all() or np.any(a<0)):raise ValueError('bad settlement')
        self.base.finish(values[:4],delays[:4])
        self.active=False

class Delivery(PreviousDelivery):
    """Synchronous single-producer entry with the V1.10 stream clock and one-shot permit."""
    def __init__(self,*,folder=FOLDER,profile='balanced',**kw):
        Stream.__init__(self,team=Team(folder,profile=profile),**kw)

    def reset(self):
        super().reset()
        self._bookmark=None

    def _step(self,seq,end_ns,rms,want,now):
        # Booking the old time costs no second measurement or trigger. The IMU
        # is already streaming continuously. Publish a reading only on closure.
        observed=self._bookmark if self._bookmark and self._bookmark[1]==seq else None
        if observed:self._bookmark=None
        row=super()._step(seq,end_ns,rms,want,now)
        if row['state']=='reset':return row
        if observed:
            row['passive_reading']=dict(request_seq=observed[0],target_seq=seq,
                                        observed_ns=end_ns,rms=float(rms))
        if row['state']=='selected' and row['decision']!='oner':
            self._release=None
        if 'passive_slot' in row:
            if self._bookmark is not None or row['passive_slot']!=seq-row['request_seq']:
                return self._reset('invalid_bookmark')
            if self._now()<=min(row['request_end_ns']+900_000_000,end_ns+20_000_000):
                self._bookmark=(row['request_seq'],seq+2)
                row['passive_target']=seq+2
            else:
                row['passive_expired']=True
        return row
