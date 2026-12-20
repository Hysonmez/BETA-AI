"""For a consumer that may skip take(): preserve observations but count delivered risk only."""
import math
from numbers import Real
from .wave17 import GuardedPlanner,Calibration

class CheckedCalibration(Calibration):
    def commit(self,mu,scale,yes):
        if (not all(isinstance(v,Real) and not isinstance(v,bool) and math.isfinite(v) for v in (mu,scale))
                or mu<0 or scale<=0 or not isinstance(yes,bool)):
            raise ValueError('invalid commitment')
        super().commit(mu,scale,yes)

class Delivery(GuardedPlanner):
    """Single-threaded synchronous handoff with a validated calibration interface.

    A positive row that was never taken cannot count as delivered. Its target
    motion is still genuine delayed information, as for any abstention.
    """
    def reset(self):
        super().reset()
        self._core.cal=CheckedCalibration(self._core.cfg)
    def _step(self,seq,end_ns,rms,want,now):
        t=self._ticket
        if t is not None and seq==t.due and t.approved and not t.taken:
            mu,scale,_=self._core.cal.pending
            self._core.cal.pending=(mu,scale,False)
        return super()._step(seq,end_ns,rms,want,now)
