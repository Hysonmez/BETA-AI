"""1 Hz causal temperature trend and short lead rise advisory."""
from collections import deque
from statistics import fmean, median
from .dongu import ESIK, UFUK


class Temperature:
    def __init__(self):
        self.samples = deque(maxlen=93)
        self.last = self.event = -100
        self.i = -1
        self.wait = deque()
        self.error = 0.
        self.count = 0

    def update(self, temp, event):
        self.i += 1
        self.samples.append(temp)
        x = list(self.samples)
        if event:
            self.event = self.i
        if len(self.wait) == UFUK:
            old = self.wait.popleft()
            if old is not None:
                self.error += abs(temp-old)
                self.count += 1
        estimate = None
        if len(x)>=10:
            now = fmean(x[-3:])
            trend = .9*(now-fmean(x[-6:-3])) + .35*(now-fmean(x[-9:-6]))
            # A short series has no 90 s context. Never pad it with future values.
            if len(x)==93:
                trend -= .1*(now-fmean(x[:3]))
            estimate = round(temp+max(-.20,min(.20,trend)),4)
        self.wait.append(estimate)
        # Aim for the centre of the five-sample median, two steps before
        # confirmation. An event still requires the original 0.08 C test.
        signal = False
        if len(x)>=13 and self.i-self.last>UFUK and self.i-self.event>UFUK-2:
            base = median(x[-13:-8])
            a,b,c = x[-3:]
            sustained = a<=b<=c and b-base>=.03 and c-base>=.07
            strong = min(a,b,c)-base>=ESIK
            signal = sustained or strong
        if signal:
            self.last = self.i
        active = self.last>self.event and self.i-self.last<UFUK
        return estimate,signal,active
