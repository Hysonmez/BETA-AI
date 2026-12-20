"""Incremental expert decisions. No reference labels in step()."""
from dataclasses import replace
import numpy as np
from .route18 import Router, NAMES
from .wave17 import Planner as Wave
from .stop16 import Planner as Stop
from .mission10 import Planner as Rank
from .predict09 import Candidate


def experts():
    rank=Rank(Candidate())
    rank.profile=replace(rank.profile,cap=8)
    return Wave(),Stop(),rank


def agreement(model,slots,yes):
    # Same-slot decisions are both available now. An unresolved reference
    # has slot -1. The decision is never held for a later forecast.
    return bool(model and yes[model] and slots[model]==slots[0] and not yes[0])


class Team:
    def __init__(self, models=None, router=None):
        self.models=experts() if models is None else tuple(models)
        self.router=router if router is not None else Router()
        if len(self.models)!=3 or any(m.profile.cap!=8 for m in self.models):
            raise ValueError('three experts with the same horizon required')
        self.reset()

    def reset(self):
        for m in self.models:
            m.reset()
        self.router.reset()
        self.active=False
        self.route=None
        self.decisions=[None]*3

    def step(self,history,slot):
        if slot==0:
            if self.active:
                raise RuntimeError('unsettled request')
            self.route=self.router.begin(history)
            self.active=True
            self.decisions=[None]*3
            self.index=0
            self.veto=False
        if not self.active or slot!=self.index or not 0<=slot<=8 or all(self.decisions):
            raise ValueError('invalid or skipped decision step')
        self.index+=1
        for i,m in enumerate(self.models):
            if self.decisions[i] is not None:
                continue
            row=m.evaluate(history,slot)
            if (row.get('fallback',True) or row.get('slot')!=slot or
                    row.get('state') not in ('selected','wait') or
                    not np.isfinite([row['estimate'],row['upper']]).all()):
                raise RuntimeError('invalid expert output')
            if row['state']=='selected':
                self.decisions[i]=row
        chosen=self.route['model']
        entry=self.decisions[chosen]
        if entry is None:
            return dict(state='wait',decision='bekle',slot=slot)
        if entry['slot']!=slot:
            return dict(state='shadow',decision='temkinli',slot=slot)
        self.veto=agreement(chosen,[a['slot'] if a else -1 for a in self.decisions],
                            [a and a['decision']=='oner' for a in self.decisions])
        event=dict(entry,model=NAMES[chosen],veto=self.veto)
        if self.veto:
            event.update(decision='temkinli',reason='same_target_disagreement')
        return event

    def finish(self,values,delays):
        if not self.active or not all(self.decisions):
            raise RuntimeError('missing expert selections')
        self.router.observe(values,delays,[a['decision']=='oner' for a in self.decisions])
        for model,row,value in zip(self.models,self.decisions,values,strict=True):
            model.cal.observe(row['estimate'],float(value))
        self.active=False
