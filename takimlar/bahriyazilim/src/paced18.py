"""Same policy as Team, staggered shadow inference outside the release path."""
import numpy as np
from .ensemble18 import Team, agreement
from .route18 import NAMES
from .stream18 import Delivery


class Scheduled(Team):
    """Single active request. Keep nine completed histories, replay at most one
    deferred forward pass per subsequent input block. Only selected and V1.7
    need a score before handoff. All evaluations use the original input slot."""
    def reset(self):
        super().reset()
        self.cache=[]
        self.cursor=[0]*3
        self.index=0

    def _advance(self,i):
        if self.decisions[i] is not None:
            return
        slot=self.cursor[i]
        if slot>=len(self.cache) or slot>8:
            raise RuntimeError('unavailable history')
        row=self.models[i].evaluate(self.cache[slot],slot)
        if (row.get('fallback',True) or row.get('slot')!=slot or
                row.get('state') not in ('selected','wait') or
                not np.isfinite([row['estimate'],row['upper']]).all() or
                row['estimate']<0 or row['upper']<0):
            raise RuntimeError('invalid expert output')
        self.cursor[i]+=1
        if row['state']=='selected':
            if row['decision'] not in ('oner','temkinli'):
                raise RuntimeError('invalid decision')
            self.decisions[i]=row
        elif slot==8:
            raise RuntimeError('expert missed its horizon')

    def step(self,history,slot):
        if slot==0:
            if self.active:
                raise RuntimeError('unsettled request')
            self.route=self.router.begin(history)
            self.active=True
            self.cache=[]
            self.cursor=[0]*3
            self.decisions=[None]*3
            self.index=0
            self.veto=False
        if not self.active or slot!=self.index or all(self.decisions) or not 0<=slot<=26:
            raise ValueError('unexpected scheduling slot')
        self.index+=1
        if slot<=8:
            h=np.array(history,copy=True)
            if h.shape!=(20,3) or not np.isfinite(h).all() or abs(h).max()>1000:
                raise ValueError('invalid block')
            self.cache.append(h)
        m=self.route['model']
        if self.decisions[m] is None:
            self._advance(m)
            if m!=0:
                self._advance(0)
            if self.decisions[m] is None:
                return dict(state='wait',decision='bekle',slot=slot)
            self.veto=agreement(m,[a['slot'] if a else -1 for a in self.decisions],
                                [a and a['decision']=='oner' for a in self.decisions])
            event=dict(self.decisions[m],model=NAMES[m],veto=self.veto)
            if self.veto:
                event.update(decision='temkinli',reason='same_target_disagreement')
            return event
        # The sensor producer keeps running after the immutable release.
        i=next(j for j,a in enumerate(self.decisions) if a is None)
        self._advance(i)
        return dict(state='shadow',decision='temkinli',slot=slot)


class PacedDelivery(Delivery):
    def __init__(self, **kwargs):
        super().__init__(team=Scheduled(),**kwargs)
