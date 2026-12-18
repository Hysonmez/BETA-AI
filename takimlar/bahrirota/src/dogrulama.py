"""Causal acquisition guard for streams WITHOUT an explicit reference."""
import math
from takip import Tracker


class BoundaryTracker(Tracker):
    """Three consistent observations before a weak or initially high track.

    High-quality sub-limit measurements can start immediately. A rising
    established track does not incur a second delay at the limit.
    """
    def __init__(self, limit):
        super().__init__(limit)
        self.previous = None
        self.run = 0

    def update(self,t,value,score=0.,reason=''):
        if self.last is not None and (t<=self.last or t-self.last>1.5):
            self.__init__(self.limit)
        if self.q and t-self.q[-1][0]>1.5:
            self.__init__(self.limit)
        if value is None or not math.isfinite(value):
            self.run=0
            self.previous=None
        else:
            close = False
            if self.previous is not None:
                stamp,level=self.previous
                dt=t-stamp
                close=0<dt<=.45 and abs(level-value)<=.30+2.5*dt
            self.run=min(3,self.run+1) if close else 1
            self.previous=(t,value)
            if self.run<3 and (score<.85 or value>=self.limit) and not self.latch:
                reason=('Yüksek seviye adayı doğrulanıyor' if value>=self.limit else
                        'Yüzey sürekliliği doğrulanıyor')
                value=None
        return super().update(t,value,score,reason)
