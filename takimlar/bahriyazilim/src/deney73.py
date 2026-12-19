"""İDA laboratuvarının çevre bilgisi ve yalnız gösterim amaçlı tahmini."""
from collections import deque
from functools import lru_cache
from pathlib import Path
from statistics import median
import math

from iklim7.iklim import csv_oku

SOURCES = ('egitim', 'dogrulama', 'kalibrasyon420')


@lru_cache(maxsize=1)
def ranges():
    folder = Path(__file__).resolve().parents[1]/'training/iklim7'
    return {name: [(min(v), max(v)) for v in zip(*csv_oku(folder/(name+'.csv')))]
            for name in SOURCES}


def environment(temp, rh):
    # Magnus over liquid water. No surface temperature is measured.
    dew = gap = None
    if -45 <= temp <= 60 and 0 < rh <= 100:
        g = math.log(rh/100) + 17.62*temp/(243.12+temp)
        point = 243.12*g/(17.62-g)
        if point >= -45:
            dew, gap = round(point, 2), round(max(0., temp-point), 2)
    outside = [k for k, v, (lo,hi) in zip(('temp','rh'),(temp,rh),ranges()['egitim'])
               if not lo <= v <= hi]
    return dict(dew=dew, dew_gap=gap, near_saturation=gap is not None and gap <= 2,
                outside_training=outside, in_range=not outside)


class Conditional:
    """Last continuous 3 s of measured values only. No alarm or actuation."""
    def __init__(self):
        self.points = deque(maxlen=90)
        self.lost = False

    def update(self, t, cm, limit, since=None):
        if cm is not None:
            if self.lost or (self.points and not 0 < t-self.points[-1][0] <= .65):
                self.points.clear()
            self.points.append((t,cm))
            self.lost = False
            return None
        self.lost = True
        # Discard repeated frames retroactively once a freeze has been confirmed.
        if since is not None:
            while self.points and self.points[-1][0] > since+1e-6:
                self.points.pop()
        if not self.points:
            return None
        end, last = self.points[-1]
        age = t-end
        if not 0 <= age <= 10 or last >= limit:
            return None
        pts = [(x,y) for x,y in self.points if x >= end-3.-1e-6]
        if len(pts)<8 or end-pts[0][0]<1.5:
            return None
        rate = median((v-y)/(u-x) for i,(x,y) in enumerate(pts)
                      for u,v in pts[i+1:] if u-x >= .4-1e-6)
        residual = median(abs(y-last-rate*(x-end)) for x,y in pts)
        if rate < .05 or residual > .25:
            return None
        horizon = (limit-last)/rate
        if horizon>10:
            return None
        return dict(remaining_s=round(max(0.,horizon-age),1),
                    age_s=round(age,1), rate_cm_s=round(rate,3),
                    possible=age>=horizon)
