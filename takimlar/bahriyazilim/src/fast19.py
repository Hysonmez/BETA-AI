"""Lower-overhead inference for the frozen V1.9 decision process.

One forward pass for the complete block. Same planners and feedback rule.
The second graph is evaluated only on the current, selected raw history.
"""
import hashlib,json
import numpy as np
from .team19 import Team,Delivery
from .stream18 import Delivery as Stream
from .fusion19 import DOC,MODEL
from .predict09 import session

class Clock:
    def __init__(self):
        meta=json.loads((DOC/'fast/clock.json').read_text())
        if hashlib.sha256((MODEL/'fast/clock.onnx').read_bytes()).hexdigest()!=meta['sha256']:
            raise RuntimeError('clock bundle checksum')
        for f,digest in meta['source'].items():
            if hashlib.sha256((MODEL.parent/(f+'.onnx')).read_bytes()).hexdigest()!=digest:
                raise RuntimeError('clock source mismatch')
        self.net=session('v19/fast/clock.onnx')
        self.current=None

    def begin(self,history):
        self.current=None
        h=np.asarray(history,dtype='f')
        if h.shape!=(20,3) or not np.isfinite(h).all() or abs(h).max()>1000:
            raise ValueError('invalid completed blocks')
        try:
            out=self.net.run(None,{'gyro':np.ascontiguousarray(h[None])})
        except Exception as exc:
            raise RuntimeError('block inference') from exc
        if (len(out)!=4 or [a.shape for a in out]!=[(1,31),(1,31),(1,10),(1,1)]
                or not all(np.isfinite(x).all() for x in out) or out[3][0,0]<=0):
            raise RuntimeError('bad clock output')
        self.current=out

    def scores(self,_):
        if self.current is None:raise RuntimeError('no current block')
        return self.current[2][0],float(self.current[3][0,0])

class Head:
    def __init__(self,clock,index):
        self.clock=clock
        self.index=index
    def infer(self,_):
        if self.clock.current is None:raise RuntimeError('no current block')
        return self.clock.current[self.index]

class FastTeam(Team):
    def __init__(self,*,raw_bundle=True):
        super().__init__()
        self.clock=Clock()
        for i,tap in enumerate(self.taps):tap.net=Head(self.clock,i)
        self.models[2].model.scores=self.clock.scores
        if raw_bundle:
            from .fasthf19 import Predictor
            self.hf=Predictor()

    def step(self,history,slot,raw=None):
        try:
            self.clock.begin(history)
            row=super().step(history,slot,raw)
            if 'weights' in row:row['weights']=list(row['weights'])
            return row
        except (ValueError,RuntimeError):
            self.reset()
            raise
        except Exception as exc:
            self.reset()
            raise RuntimeError('unavailable prediction') from exc
        finally:
            self.clock.current=None

class FastDelivery(Delivery):
    def __init__(self,**kw):
        Stream.__init__(self,team=FastTeam(),**kw)
    def push_samples(self,seq,end_ns,raw,request=None):
        # Suppress repeated packet runs, including nonconstant frozen FIFOs.
        if (len(self.sensor)>=3 and np.array_equal(self.sensor[-1],raw)
                and all(np.array_equal(x,raw) for x in list(self.sensor)[-3:])):
            return self._reset('repeated_block')
        return super().push_samples(seq,end_ns,raw,request)
