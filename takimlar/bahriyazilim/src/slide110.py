"""Optional per-packet, first-offer research policy. No action or future input."""
from collections import deque
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .fasthf19 import Predictor
from .fast19 import Clock

LIMIT = 1.5
CAP = 80                      # one sample at a time instead of eight blocks
DEADLINE_NS = 900_000_000
PREP_SAMPLES = 10
TARGET_SAMPLES = 10


@dataclass(frozen=True)
class Score:
    probability: float
    upper: float
    wave: float | None
    strong: bool

    @property
    def raw(self):
        return self.probability >= .90 and self.upper <= LIMIT

    @property
    def agreed(self):
        return self.raw and self.wave is not None and self.wave <= LIMIT


@dataclass(frozen=True)
class Selection:
    seq: int
    offset: int
    stamp_ns: int
    score: Score

    @property
    def target(self):
        start = self.seq + PREP_SAMPLES + 1
        return start, start + TARGET_SAMPLES - 1


class Models:
    """Use frozen predictors on the same end sample. No V1.8 router in this mode."""
    def __init__(self):
        self.hf = Predictor()
        self.clock = Clock()

    def __call__(self, history, *, raw=None):
        h = np.asarray(history)
        if (h.shape != (200,3) or not np.isfinite(h).all() or np.max(np.abs(h))>1000
                or not np.any(np.diff(h[-80:],axis=0))):
            raise ValueError('invalid or frozen history')
        z = self.hf.infer(h[-80:] if raw is None else raw)
        wave = None
        if z['prob'] >= .90 and z['upper'] <= LIMIT:
            self.clock.begin(h.astype('d').reshape(20,10,3).mean(1))
            wave = float(self.clock.current[0][0,0])
        return Score(z['prob'],z['upper'],wave,bool(z['offer'] and z['upper']<=LIMIT))


class FirstOffer:
    """One producer, one current request. Push only completed readings in order.

    After selection, the next ten unseen samples are preparation. The following
    ten define the target. The actual end deadline must be checked separately
    once that target has closed. Expired or missed targets are never retried.
    """
    def __init__(self, models=None):
        self.models = models if models is not None else Models()
        self.reset()

    def reset(self):
        self.history = deque(maxlen=200)
        self.last = self.start = None

    def push(self, seq, stamp_ns, reading, *, request=False):
        try:
            x = np.array(reading,dtype=np.float32,copy=True)
            if (any(not isinstance(v,Integral) or isinstance(v,bool) or v<0
                    for v in (seq,stamp_ns)) or type(request) is not bool or
                    x.shape!=(3,) or not np.isfinite(x).all() or max(abs(x))>1000):
                raise ValueError('invalid sample')
            seq,stamp_ns = int(seq),int(stamp_ns)
            if self.last is not None:
                prev,last_ns = self.last
                if seq!=prev+1 or not 0<stamp_ns-last_ns<=150_000_000:
                    raise ValueError('sample gap')
            self.history.append(x)
            self.last = seq,stamp_ns
            if request:
                if self.start is not None or len(self.history)!=200:
                    raise ValueError('busy or insufficient history')
                self.start = self.last
            if self.start is None:
                return None
            offset = seq-self.start[0]
            if stamp_ns-self.start[1]>DEADLINE_NS:
                self.start = None
                return None
            score = self.models(np.asarray(self.history))
            if offset==CAP or score.agreed:
                self.start = None
            if score.agreed:
                return Selection(seq,offset,stamp_ns,score)
            return None
        except Exception:
            self.reset()
            raise
