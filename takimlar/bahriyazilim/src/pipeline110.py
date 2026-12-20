"""Single-sensor production adapter for already calibrated 100 Hz blocks.

Every packet is checked once before retention. The 20 per-block mean vectors,
80-row short window and 200-row long window all use the same owned copies.
No input method can substitute a history from a different clock or sensor.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .stream18 import Delivery as Stream
from .upgrade110 import validate,extend,LIMIT
from .dispatch110 import Slot
from .realtime110 import Realtime

class _Joined(Realtime):
    def step(self,history,slot):
        if self.six is None:raise RuntimeError('incomplete rolling buffer')
        try:
            row=self._run(history,slot,self.six[-80:,:3])
            if row['state']=='selected':
                row.update(watch=0,veto=int(self.timing.veto))
                extend(row,self.six,self.six_net)
            return dict(row)
        finally:self.clock.current=None

class Delivery(Stream):
    """Use push_imu only. Call take once on the same event within its deadline."""
    def __init__(self,**kw):
        super().__init__(team=_Joined(),**kw)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='stabil')
        self.pool.submit(bool,True).result()
        self.slot=Slot(self.team.six_net,self.pool)
        self.team.six_net=self.slot
        self.closed=False

    def reset(self):
        super().reset()
        self.imu=deque(maxlen=20)
        self.powers=deque(maxlen=20)
        self.extrema=deque(maxlen=8)

    def push(self,*args,**kwargs):
        return self._reset('mixed')

    def push_imu(self,seq,end_ns,raw,request=None):
        if self.closed:raise RuntimeError('closed')
        try:x=validate(raw,10).copy()
        except (ValueError,TypeError,OverflowError):return self._reset('samples')
        g=x[:,:3]
        if len(self.imu)>=3 and all(np.array_equal(a[:,:3],g) for a in list(self.imu)[-3:][::-1]):
            return self._reset('repeated_block')
        self.extrema.append(g[0].copy() if np.all(g==g[0]) else None)
        if (len(self.extrema)==8 and self.extrema[-1] is not None and
                all(v is not None and np.array_equal(v,g[0]) for v in self.extrema)):
            return self._reset('frozen')
        self.imu.append(x)
        rms=float(np.sqrt((g*g).sum()/10))
        self.powers.append(rms)
        return super().push(seq,end_ns,g.mean(0),rms,request)

    def _step(self,seq,end_ns,rms,want,now):
        scheduled=(want or self._request is not None and not all(self.team.decisions))
        if scheduled and len(self.imu)==20:
            self.team.six=np.concatenate(self.imu)
            if rms<=LIMIT<self.powers[-2]:self.slot.start(self.team.six)
        try:
            row=super()._step(seq,end_ns,rms,want,now)
            self.slot.finish()
            return row
        except Exception:
            self.reset()
            raise
        finally:self.slot.finish()

    def close(self):
        self.closed=True
        self.reset()
        self.pool.shutdown(wait=True,cancel_futures=True)
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
