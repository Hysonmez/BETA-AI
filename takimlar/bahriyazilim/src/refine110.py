"""Causal, single-IMU early decision. Calibrated outside evaluation voyages."""
import json
from pathlib import Path
import hashlib
import math
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'model/v110/refine'
DOC=ROOT/'docs/v110/refine'
SEEDS=(1101,1102)
LIMIT=1.5


def accept(mu,upper,prob,cutoff,bound):
    return (mu<=LIMIT)&(prob>=cutoff)&((upper<=LIMIT) if bound else True)


def session(data):
    import onnxruntime as ort
    opt=ort.SessionOptions()
    opt.inter_op_num_threads=opt.intra_op_num_threads=1
    return ort.InferenceSession(data,opt,providers=['CPUExecutionProvider'])


class Predictor:
    def __init__(self):
        info=json.loads((MODEL/'policy.json').read_text())
        raw=(MODEL/'six.onnx').read_bytes()
        if hashlib.sha256(raw).hexdigest()!=info['sha256']:
            raise ValueError('wrong model')
        self.engine=session(raw)
        self.cutoff=info['p']
        self.bound=info['bound']
        if not .5<=self.cutoff<=.99 or not isinstance(self.bound,bool):
            raise ValueError('operating point')

    def infer(self,g):
        x=np.asarray(g,dtype='f')
        if x.shape!=(200,6) or not np.max(np.abs(x))<=2000:
            raise ValueError('expected last 200 finite XYZ gyro + XYZ acceleration rows')
        mu,upper,p=self.engine.run(None,{'raw':x[None]})[0][0].tolist()
        if not (0<=mu<=upper and math.isfinite(upper) and -1.e-6<=p<=1.000001):
            raise ValueError('bad score')
        p=max(0.,min(1.,p))  # tolerate float32 sigmoid round-off only
        return dict(mu=mu,upper=upper,prob=p,offer=bool(accept(mu,upper,p,self.cutoff,self.bound)))
