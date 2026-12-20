"""First closed rolling target passing sample and duration checks. No advance offer."""
from collections import deque
from dataclasses import dataclass
import math

from .buffer110 import BLOCK, DEADLINE_NS, LIMIT_DPS, BufferedSelector, TelemetryFault


DURATION_NS=100_000_000


@dataclass(frozen=True)
class Cut:
    """Raw backing records, including the hold anchor and all ten samples for verification."""
    start_seq: int
    stamps_ns: tuple
    gyro: tuple
    begin_ns: int  # exact left boundary, possibly between packets

    @property
    def duration_ns(self):
        return self.stamps_ns[-1]-self.begin_ns


@dataclass(frozen=True)
class Decision:
    request_seq: int
    request_ns: int
    end_seq: int
    end_ns: int
    ready_ns: int
    checked: int
    rms10: float | None
    weighted: float | None

    @property
    def usable(self):
        return self.rms10 is not None and self.ready_ns-self.request_ns<=DEADLINE_NS


class RollingSelector(BufferedSelector):
    """Single producer, same telemetry/freshness checks and one-shot take as fixed mode.

    Use monotonically stamped physical readings. Ten readings after each request
    are strictly skipped. Decisions are about a window that has already closed.
    """
    def reset(self):
        super().reset()
        # Base cadence guard requires at least 40 ms per 10 steps. Therefore 31
        # consecutive readings cover at least 120 ms, including the hold anchor.
        self._raw=deque(maxlen=3*BLOCK+1)
        self._checked=0

    @property
    def last_clock_ns(self):
        return self._now

    def expire(self):
        """Optional watchdog during a stream pause. Never produces a cut."""
        try:
            if self.pending is not None and self._clock()-self.pending[1]>DEADLINE_NS:
                self.reset()
                return True
            return False
        except TelemetryFault:
            self.reset()
            raise

    def _finish(self,cut=None,rms=None,weighted=None):
        now=self._clock()
        end=self.history[-1][0]
        if now-end>self.max_age_ns:
            raise TelemetryFault('stale')
        result=Decision(*self.pending,self._seq,end,now,self._checked,rms,weighted)
        self.pending=None
        self._raw.clear()
        if result.usable:
            self._ticket=(result,cut)
        return result

    def push(self,seq,stamp_ns,gyro,*,request=False):
        """Return metadata upon first dual pass or timeout. Only take() returns data."""
        self._ticket=None
        try:
            self._append(seq,stamp_ns,gyro)
            if type(request) is not bool:
                raise TelemetryFault('request')
            if request:
                if self.pending is not None or len(self.history)!=BLOCK:
                    raise TelemetryFault('busy_or_warming')
                self.pending=(self._seq,int(stamp_ns))
                self._checked=0
                self._raw.clear()
            if self.pending is None:
                return None
            origin,start=self.pending
            if self._now-start>DEADLINE_NS:
                return self._finish()
            if self._seq-origin<=BLOCK:
                return None
            stamp,xyz=self.history[-1]
            self._raw.append((stamp,xyz,math.fsum(v*v for v in xyz)))
            left=stamp-DURATION_NS
            if len(self._raw)<BLOCK or self._raw[0][0]>left:
                return None
            self._checked+=1
            rms=math.sqrt(math.fsum(self._raw[-i][2] for i in range(1,BLOCK+1))/BLOCK)
            if rms>LIMIT_DPS:
                return None
            # ZOH integral over [left,stamp). The closing reading belongs to
            # the ten-sample check but is never projected into the future.
            right=stamp
            parts=[]
            for i in range(len(self._raw)-2,-1,-1):
                t,_,power=self._raw[i]
                parts.append((right-max(t,left))*power)
                if t<=left:
                    break
                right=t
            weighted=math.sqrt(math.fsum(parts)/DURATION_NS)
            if weighted>LIMIT_DPS:
                return None
            first=min(i,len(self._raw)-BLOCK)
            times,samples,_=zip(*tuple(self._raw)[first:])
            cut=Cut(self._seq-len(times)+1,times,samples,left)
            return self._finish(cut,rms,weighted)
        except TelemetryFault:
            self.reset()
            raise
