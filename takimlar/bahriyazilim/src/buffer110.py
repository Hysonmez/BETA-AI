"""Post-capture gyro windows for an already running recorder. No predictions or actuators.

Caller and acquisition timestamps must share one monotonic nanosecond clock.
Each request starts on a completed reading. Skip 10 preparation readings, then
inspect at most nine successive 10-reading targets, once each, only at closure.
"""
from collections import deque
from collections.abc import Mapping, Set
from dataclasses import dataclass
import math
from numbers import Integral, Real
import time

BLOCK = 10
SLOTS = 9
LIMIT_DPS = 1.5
DEADLINE_NS = 900_000_000
MAX_GAP_NS = 50_000_000
MIN_BLOCK_NS = 40_000_000
MAX_BLOCK_NS = 160_000_000


class TelemetryFault(ValueError):
    """The partial window and outstanding delivery, if any, have been discarded."""


@dataclass(frozen=True)
class Window:
    start_seq: int
    stamps_ns: tuple
    gyro: tuple
    rms: float


@dataclass(frozen=True)
class Result:
    request_seq: int
    request_ns: int
    first_end_ns: int
    end_ns: int
    ready_ns: int
    slot: int
    rms: float | None

    @property
    def target_on_time(self):
        return self.end_ns-self.first_end_ns <= DEADLINE_NS

    @property
    def request_on_time(self):
        return self.ready_ns-self.request_ns <= DEADLINE_NS

    @property
    def usable(self):
        return self.rms is not None and self.target_on_time and self.request_on_time


def _valid(v):
    return isinstance(v,Integral) and not isinstance(v,bool) and v>=0


class BufferedSelector:
    """Single producer. An immutable result is returned on first match or exhaustion.

    Late matches retain metadata for audit. Only take() can deliver a window,
    once, before the next push and within both the freshness and request budgets.
    Samples need a physical sequence number, not one re-created after packet loss.
    """
    def __init__(self, *, clock_ns=time.monotonic_ns, max_age_ns=100_000_000):
        if not _valid(max_age_ns):
            raise ValueError('invalid freshness budget')
        self.clock_ns=clock_ns
        self.max_age_ns=int(max_age_ns)
        self.reset()

    def reset(self):
        self.history=deque(maxlen=BLOCK)
        self.pending=None
        self._first=None
        self._seq=None
        self._now=None
        self._still=self._repeated=0
        self._ticket=None

    def _clock(self):
        try:
            now=self.clock_ns()
        except Exception as exc:
            raise TelemetryFault('clock') from exc
        if not _valid(now) or (self._now is not None and now<self._now):
            raise TelemetryFault('clock')
        self._now=int(now)
        return self._now

    def take(self,result):
        if self._ticket is None or self._ticket[0] is not result:
            return None
        _,window=self._ticket
        self._ticket=None
        try:
            now=self._clock()
        except TelemetryFault:
            self.reset()
            return None
        if now-result.request_ns>DEADLINE_NS or now-result.end_ns>self.max_age_ns:
            return None
        return window

    def _append(self,seq,stamp,gyro):
        if not _valid(seq) or (self._seq is not None and int(seq)!=self._seq+1):
            raise TelemetryFault('sequence')
        if not _valid(stamp):
            raise TelemetryFault('timestamp')
        stamp=int(stamp)
        age=self._clock()-stamp
        if age<0 or age>self.max_age_ns:
            raise TelemetryFault('stale')
        try:
            if isinstance(gyro,(str,bytes,bytearray,Mapping,Set)):
                raise ValueError
            values=tuple(gyro)
            if len(values)!=3 or not all(isinstance(v,Real) and not isinstance(v,bool) for v in values):
                raise ValueError
            xyz=tuple(float(v) for v in values)
        except (TypeError,ValueError,OverflowError) as exc:
            raise TelemetryFault('sample') from exc
        if not all(abs(v)<=1000 for v in xyz):
            raise TelemetryFault('sample')
        if self.history:
            then,last=self.history[-1]
            if not 0<stamp-then<=MAX_GAP_NS:
                raise TelemetryFault('timestamp')
            self._still=self._still+1 if last==xyz else 0
        if len(self.history)==BLOCK:
            then,prior=self.history[0]
            if not MIN_BLOCK_NS<=stamp-then<=MAX_BLOCK_NS:
                raise TelemetryFault('cadence')
            self._repeated=self._repeated+1 if prior==xyz else 0
        if self._still>=24 or self._repeated>=3*BLOCK:
            raise TelemetryFault('frozen')
        self.history.append((stamp,xyz))
        self._seq=int(seq)

    def push(self,seq,stamp_ns,gyro,*,request=False):
        """Consume a single completed reading. No RMS, target or future time is accepted."""
        self._ticket=None
        try:
            self._append(seq,stamp_ns,gyro)
            if type(request) is not bool:
                raise TelemetryFault('request')
            if request:
                if self.pending is not None or len(self.history)!=BLOCK:
                    raise TelemetryFault('busy_or_warming')
                self.pending=(int(seq),int(stamp_ns))
                self._first=None
            if self.pending is None:
                return None
            origin,start=self.pending
            elapsed=self._seq-origin
            if elapsed<2*BLOCK or elapsed%BLOCK:
                return None
            slot=elapsed//BLOCK-2
            end=int(stamp_ns)
            if slot==0:
                self._first=end
            times,samples=zip(*self.history)
            rms=math.sqrt(math.fsum(v*v for triple in samples for v in triple)/BLOCK)
            window=None
            if rms<=LIMIT_DPS:
                window=Window(self._seq-BLOCK+1,times,samples,rms)
            elif slot<SLOTS-1 and end-self._first<DEADLINE_NS:
                return None
            now=self._clock()
            if now-end>self.max_age_ns:
                raise TelemetryFault('stale')
            result=Result(origin,start,self._first,end,now,slot,rms if window else None)
            self.pending=None
            if result.usable:
                self._ticket=(result,window)
            return result
        except TelemetryFault:
            self.reset()
            raise
