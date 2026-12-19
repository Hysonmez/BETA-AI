"""Causal pause detection and corroborated secondary readings for paired views."""
from statistics import median
from dalga import Motion, profile
from ongoru import forecast

from egilim import window
from sureklilik import LineSupport
from yuzey import HEIGHT, SurfaceTracker


def stopped(trace, t):
    """Compare recent levels only when the input stream is dense and stable."""
    samples = window(trace, t, 1.8)
    if len(samples) < 7 or t - samples[0][0] < 1.4:
        return False
    early = [v for s,v in samples if t-s >= 1.0]
    late = [v for s,v in samples if t-s <= .6]
    if min(len(early),len(late)) < 3:
        return False
    # Reject oscillating wave crests. A new rise in the last block cancels the test.
    return (max(late)-min(late) <= .12 and
            median(late)-median(early) <= .02 and late[-1]-late[0] <= .03)


def corroborate(aux, info, span):
    """A template match must agree with a fresh, independently located peak."""
    if aux is None or 'aday_satir' not in info:
        return None
    row = info['aday_satir']
    if abs((1-aux/span)*HEIGHT-row) > 2:
        return None
    return round((aux + (1-row/HEIGHT)*span)/2, 3)


class PairTracker(SurfaceTracker):
    def __init__(self, limit):
        super().__init__(limit)
        self.support = LineSupport()
        self.motion = Motion()

    def update(self, t, value, score=0., reason=''):
        r = super().update(t, value, score, reason)
        # Only shorten the unconfirmed grace period. Never suppress an ETA,
        # a cycle forecast, or an actual high-water event.
        if (r['state']=='near' and self.exit_since is not None
                and t-self.exit_since >= .4-1e-8 and r['eta'] is None
                and not self.conditional and not self.latch
                and r['cm'] < self.limit-.25 and stopped(self.q,t)):
            self.active = self.exit_since = self.candidate = None
            self.near = False
            r.update(state='steady', speed=None, note='Yükseliş durdu · Ön uyarı geri çekildi',
                     plateau=True)
        return r

    def observe(self, t, obs, image, span, info):
        r = self.update(t,*obs)
        aux = self.support.observe(image, r, span, t, info)
        # Do not feed the estimate back to the filter, alarm or template.
        if r['cm'] is not None:
            p=profile(image,span,r['cm']-span*info.get('dy',0)/HEIGHT)
            if p and p['available']:
                shift=span*info.get('dy',0)/HEIGHT
                p['side']=[round(a+shift,3) for a in p['side']]
                p['center']=p['side'][1]
            r['profil']=p
            r['hareket']=self.motion.update(t,p)
            if r['state'] in ('rising','near') and r['eta'] is not None and not self.conditional:
                r['ongoru']=forecast(self.q,t,self.limit)
        r['ek_cm'] = aux
        r['destek_cm'] = corroborate(aux, info, span)
        return r
