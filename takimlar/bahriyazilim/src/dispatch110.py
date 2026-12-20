"""Bounded speculative CPU execution. Only already acquired samples are shared.

One producer, one worker. A stale result must never reach another slot.
Use with Delivery() as stream, or call close() when finished.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .upgrade110 import LIMIT,Delivery as Serial

class Slot:
    def __init__(self,net,pool):
        self.net=net
        self.pool=pool
        self.current=None

    def start(self,x):
        if self.current is not None:raise RuntimeError('busy')
        self.current=(x,self.pool.submit(self.net.infer,x))

    def infer(self,x):
        if self.current is None:return self.net.infer(x)
        buf,future=self.current
        if x is not buf:raise RuntimeError('wrong slot')
        return future.result()

    def finish(self):
        if self.current is None:return
        _,future=self.current
        self.current=None
        if not future.cancel():future.result()

class Delivery(Serial):
    def __init__(self,**kw):
        super().__init__(**kw)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='stabil')
        self.pool.submit(bool,True).result()
        self.slot=Slot(self.team.six_net,self.pool)
        self.team.six_net=self.slot
        self.closed=False

    def _step(self,seq,end_ns,rms,want,now):
        if self.closed:raise RuntimeError('closed')
        x=self.team.six
        # The first downward crossing is necessary, but never sufficient.
        if (x is not None and rms<=LIMIT and
            (want or self._request is not None and self.team.event is None)):
            v=x[-20:-10,:3]
            if (v*v).sum()>10*LIMIT**2:
                self.slot.start(x)
        try:
            row=super()._step(seq,end_ns,rms,want,now)
            self.slot.finish()
            return row
        except Exception:
            self.reset()
            raise
        finally:
            self.slot.finish()

    def close(self):
        self.closed=True
        self.reset()
        self.pool.shutdown(wait=True,cancel_futures=True)
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
