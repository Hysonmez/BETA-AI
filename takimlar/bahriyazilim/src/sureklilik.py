"""Short-lived, independent visual readout for an established fixed-camera track."""
from collections import deque
import numpy as np
from girdi import grid
from yuzey import gray, strips

_OFF = np.arange(-8, 9)


def signature(a):
    # Centre each strip and measure shape independently of exposure.
    a = a - a.mean(axis=-2, keepdims=True)
    return a / np.maximum(1., np.linalg.norm(a, axis=-2, keepdims=True))


class LineSupport:
    """No recursive estimates. Only confirmed measurements can update the template."""
    def __init__(self):
        self.history = deque(maxlen=4)
        self.template = None
        self.last = None

    def observe(self, image, result, span, t, info):
        if self.last is not None and not 0 < t-self.last <= .65:
            self.history.clear()
            self.template = None
        self.last = t
        if not 0 < span <= 200 or 'isik' not in info:
            self.history.clear()
            self.template = None
            return None
        level = result['cm']
        if level is not None:
            row = int(round((1-info.get('brut_cm', level)/span)*192))+int(info.get('dy',0))
            if not 9 <= row < 183:
                self.history.clear()
                self.template = None
                return None
            if self.history and (t-self.history[-1][0]>.65 or abs(self.history[-1][1]-row)>6):
                self.history.clear()
            self.history.append((t,row))
            self.template = gray(grid(image)[row+_OFF]).reshape(17,10,16).mean(2)
            return None
        if (self.template is None or len(self.history)<4 or
                t-self.history[-1][0]>.65 or result['state']!='unseen' or
                result['note']!='Ortak yüzey çizgisi bulunamadı'):
            return None
        last = self.history[-1][1]
        rows = np.arange(max(9,last-5),min(183,last+6))
        patches = strips(gray(grid(image)))[rows[:,None]+_OFF]
        scores = (signature(patches)*signature(self.template)).sum(axis=1)
        votes = ((scores>.75) & (np.ptp(patches,axis=1)>6) &
                 (np.ptp(self.template,axis=0)>6))
        ranks = (scores*votes).sum(axis=1)
        j = int(ranks.argmax())
        if votes[j].sum()<6 or ranks[j]<5 or ranks[j]-np.median(ranks)<.65:
            return None
        return round(float((1-(rows[j]-int(info.get('dy',0)))/192)*span),3)
