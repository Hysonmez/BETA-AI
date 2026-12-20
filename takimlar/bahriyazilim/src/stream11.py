"""Optional adapter for a 5 Hz velocity stream and locally time-aligned IMU readings."""
from dataclasses import dataclass
import numpy as np
from .quality11 import CAP,DEADLINE

# Engineering tolerances for this recording cadence, not certified sensor limits.
PERIOD=.2
MAX_GAP=2*PERIOD
MAX_PROCESS_LAG=.100

@dataclass(frozen=True)
class Result:
    state: str
    reason: str
    index: int = -1
    stamp: float = None
    velocity: tuple = None
    age_s: float = None

class PacketWindow:
    """One 900 ms buffer. All timestamps must share a monotonic clock in seconds."""
    def __init__(self, start, model):
        if not np.isfinite(start):
            raise ValueError('start time')
        self.start=float(start)
        self.net=model
        self.error=None
        self.closed=False
        self.samples=[]

    def add(self, stamp, velocity, gyro_rms, *, imu_stamp):
        if self.closed:
            raise RuntimeError('closed')
        if self.error:
            return False
        try:
            t=float(stamp)-self.start
            age=float(stamp)-float(imu_stamp)
            v=np.asarray(velocity,dtype=float)
            g=float(gyro_rms)
            if (not np.isfinite([t,age,g]).all() or v.shape!=(3,) or
                not np.isfinite(v).all() or g<0):
                self.error='invalid_sample'
            elif not 0<=t<=DEADLINE+1e-8:
                self.error='outside_window'
            elif not 0<=age<=.060+1e-8:
                self.error='imu_skew'
            elif self.samples and t<=self.samples[-1][0]:
                self.error='out_of_order'
            elif len(self.samples)>=CAP:
                self.error='overflow'
            elif t-(self.samples[-1][0] if self.samples else 0.)>MAX_GAP+1e-8:
                self.error='packet_gap'
            else:
                self.samples.append((t,tuple(float(x) for x in v),g))
        except (TypeError, ValueError,OverflowError):
            self.error='invalid_sample'
        return self.error is None

    def finish(self, now):
        if self.closed:
            raise RuntimeError('closed')
        self.closed=True
        if self.error:
            return Result('withhold',self.error)
        lag=float(now)-self.start-DEADLINE
        if not np.isfinite(lag) or not -1e-8<=lag<=MAX_PROCESS_LAG+1e-8:
            return Result('withhold','timing')
        if len(self.samples)<3:
            return Result('withhold','insufficient_packets')
        if DEADLINE-self.samples[-1][0]>MAX_GAP+1e-8:
            return Result('withhold','packet_gap')
        times,v,rms=zip(*self.samples)
        try:
            choice=self.net.choose(times,v,rms)
            j=choice.index
            if type(j) is not int or not 0<=j<len(times):
                return Result('withhold','model_index')
        except Exception:
            # Provider execution errors must never authorize a stale record.
            return Result('withhold','model_error')
        stamp=self.start+times[j]
        return Result('retained','archived_velocity',j,stamp,v[j],max(0.,float(now)-stamp))
