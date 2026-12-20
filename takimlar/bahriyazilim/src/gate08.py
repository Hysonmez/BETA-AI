"""An alternative additive, vessel-specific upper bound. Distinct from the frozen multiplicative study."""
from .policy08 import Calibration,math
from .reliable import scale
class Additive(Calibration):
    def observe(self,mu,rms):
        if not math.isfinite(rms) or rms<0:raise ValueError('rms')
        self.res.append(rms-mu)
    def upper(self,mu):
        initial=self.cfg['quantile']*scale(mu,self.cfg)
        if len(self.res)<10:return mu+initial
        rank=min(len(self.res),math.ceil(.90*(len(self.res)+1)))
        return mu+max(initial,sorted(self.res)[rank-1])
