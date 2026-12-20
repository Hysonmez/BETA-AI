"""Exploratory two-sample preparation model. No timing decisions or actuation.

Input rows 8..207 precede untouched 208..209 and target 210..219 in slot 0.
The caller must separately enforce the lead, latency and request deadlines.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'model/v110/ready'
DOC=ROOT/'docs/v110/ready'
GAP=2
LIMIT=1.50


def check(rule):
    if rule is None:
        return
    if (not isinstance(rule,dict) or set(rule)!={'p','maximum'}
            or rule['maximum'] not in (1.,1.1,1.2,1.3,1.4,1.5)
            or isinstance(rule['p'],bool) or not isinstance(rule['p'],(int,float))
            or not .50<=rule['p']<=.999):
        raise ValueError('invalid operating point')


def approve(mu,upper,prob,rule):
    if rule is None:
        return np.zeros_like(mu,dtype=bool)
    if 'bound' in rule:  # archived nominal calibration only
        return (mu<=LIMIT)&(prob>=rule['p'])&((upper<=LIMIT) if rule['bound'] else True)
    return (mu<=LIMIT)&(prob>=rule['p'])&(upper<=rule['maximum'])


class Predictor:
    def __init__(self,folder=MODEL):
        import onnxruntime as ort
        folder=Path(folder)
        cfg=json.loads((folder/'policy.json').read_text())
        model=(folder/'ready.onnx').read_bytes()
        if cfg['gap']!=GAP or cfg['sha256']!=hashlib.sha256(model).hexdigest():
            raise ValueError('wrong preparation horizon or weights')
        self.strict=cfg['offer']
        self.monitor=cfg['watch']
        for rule in (self.strict,self.monitor):
            check(rule)
        op=ort.SessionOptions()
        op.inter_op_num_threads=op.intra_op_num_threads=1
        self.engine=ort.InferenceSession(model,op,providers=['CPUExecutionProvider'])

    def infer(self,x):
        h=np.asarray(x,dtype=np.float32)
        if (h.shape!=(200,6) or not np.max(np.abs(h[:,:3]))<=2000.
                or not np.max(np.abs(h[:,3:]))<=200.):
            raise ValueError('expected 200 finite readings, gyro XYZ °/s, acceleration XYZ m/s²')
        mu,q,p=self.engine.run(None,{'raw':h[None]})[0][0].tolist()
        if not (0<=mu<=q and math.isfinite(q) and -1.e-6<=p<=1.000001):
            raise ValueError('invalid prediction')
        p=max(0.,min(1.,p))
        offer=bool(approve(mu,q,p,self.strict))
        watch=offer or bool(approve(mu,q,p,self.monitor))
        return dict(mu=mu,upper=q,prob=p,offer=offer,watch=watch)
