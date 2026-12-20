"""One producer, no actuator. Hold a request until all shadow targets mature."""
from collections import deque
import time
import numpy as np
from .ensemble18 import Team
from .guard16 import (GuardedPlanner, _ClockFault, DEADLINE_NS, MIN_STEP_NS,
                       PREP_NS)


class Delivery(GuardedPlanner):
    """Feed all true gyro blocks, even when no recommendation is consumed.

    The expert memories represent virtual recommendations, not deliveries.
    Consumers must call take immediately on the exact current positive event.
    """
    def __init__(self, *, clock_ns=time.monotonic_ns, team=None):
        self.team=Team() if team is None else team
        self._clock=clock_ns
        self.reset()

    def reset(self):
        self.team.reset()
        self._history=deque(maxlen=20)
        self._ticket=None
        self._last=self._last_now=None
        self._count=0
        self._request=None
        self._first_end=None
        self._targets={}
        self._release=None

    @property
    def residuals(self):
        return tuple(self.team.models[0].cal.res)

    @property
    def due(self):
        return self._release

    def take(self,row):
        if self._ticket is None or self._ticket[0] is not row:
            return False
        _,deadline=self._ticket
        self._ticket=None
        try:
            return self._now()<=deadline
        except _ClockFault:
            self.reset()
            return False

    def _step(self,seq,end_ns,rms,want,now):
        self._ticket=None
        meta=dict(seq=seq,incoming='none')
        if self._request is not None:
            start,stamp=self._request
            pos=seq-start
            if pos>=2:
                if pos==2:
                    self._first_end=end_ns
                self._targets[pos-2]=(rms,(end_ns-self._first_end)*1.e-9)
                if self._release==seq:
                    meta['observed_seq']=seq
                    self._release=None
                picks=self.team.decisions
                if all(picks) and all(a['slot'] in self._targets for a in picks):
                    values,delays=zip(*(self._targets[a['slot']] for a in picks))
                    try:
                        self.team.finish(values,delays)
                    except (RuntimeError,ValueError,FloatingPointError,ArithmeticError):
                        return self._reset('feedback')
                    meta['settled']=True
                    self._request=None
                    self._targets={}
        if want:
            if self._request is not None:
                meta['incoming']='busy'
            elif len(self._history)<20:
                return dict(meta,state='warming')
            else:
                self._request=seq,end_ns
                meta['incoming']='accepted'
        if self._request is None or (self.team.active and all(self.team.decisions)):
            return dict(meta,state='idle')
        start,stamp=self._request
        j=seq-start
        meta.update(request_seq=start,request_end_ns=stamp)
        try:
            row=self.team.step(np.stack(self._history),j)
            for a in self.team.decisions:
                if a is not None and (a['estimate']<0 or a['upper']<0 or
                        a['decision'] not in ('oner','temkinli') or not 0<=a['slot']<=j):
                    raise ValueError('bad expert')
        except (RuntimeError,ValueError,KeyError,IndexError,ArithmeticError,TypeError):
            return self._reset('expert')
        row.update(meta)
        now=self._now()
        if row['state']=='selected':
            due=seq+2
            cutoff=min(stamp+DEADLINE_NS,end_ns+MIN_STEP_NS-PREP_NS)
            row.update(target_seq=due,release_by_ns=cutoff,checked_ns=now)
            if now>cutoff:
                row.update(state='aborted',decision='temkinli',fallback=True,
                           reason='deadline' if now>stamp+DEADLINE_NS else 'preparation')
            else:
                self._release=due
                if row['decision']=='oner':
                    self._ticket=(row,cutoff)
        return row
