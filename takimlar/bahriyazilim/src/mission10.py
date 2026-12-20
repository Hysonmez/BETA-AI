"""V1.0. Keep GRU ranking fixed. Adapt the residual scale to recent vessel dynamics."""
import math
import numpy as np
from .mission09 import Planner as Legacy, PROFILES
from .gate08 import Additive
from .reliable import scale

def motion_scale(history):
    x = np.asarray(history, dtype=np.float64)
    if x.shape != (20, 3) or not np.isfinite(x).all():
        raise ValueError("expected 20 finite gyro vectors")
    return 0.1 + float(np.sqrt(np.mean(np.sum(np.diff(x, axis=0)**2, axis=1))))

class VesselMargin(Additive):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.pending_scale = None

    def upper(self, mu):
        initial = self.cfg['quantile'] * scale(mu, self.cfg)
        if len(self.res) < 10:
            return mu + initial
        rank = min(len(self.res), math.ceil(.90 * (len(self.res) + 1)))
        local = sorted(self.res)[rank-1] * self.pending_scale
        return mu + max(initial, local)

    def observe(self, mu, rms):
        if self.pending_scale is None:
            raise RuntimeError("no matching prediction")
        if not math.isfinite(rms) or rms < 0 or not math.isfinite(mu):
            raise ValueError("invalid observation")
        self.res.append((rms - mu) / self.pending_scale)
        self.pending_scale = None

class Planner(Legacy):
    def reset(self):
        super().reset()
        if self.name == 'standard':
            self.cal = VesselMargin(self.model.cfg)

    def evaluate(self, g, j):
        adaptive = isinstance(self.cal, VesselMargin)
        if adaptive:
            self.cal.pending_scale = motion_scale(g)
        r = super().evaluate(g, j)
        if r['fallback']:
            cause = 'model_fault'
        elif r['state'] == 'wait':
            cause = 'better_later'
        elif r['estimate'] > self.profile.budget:
            cause = 'motion'
        elif r['upper'] > self.profile.budget:
            cause = 'uncertain'
        else:
            cause = 'within_budget'
        r.update(cause=cause, margin=r['upper']-r['estimate'],
                 dynamics=self.cal.pending_scale if adaptive else None)
        return r

    def push(self, t, g, rms, request=None):
        event = super().push(t, g, rms, request)
        if event.get('fallback'):
            event['cause'] = 'model_fault'
        return event
