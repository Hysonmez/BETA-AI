"""One CPU call for the same frozen 100 Hz ensemble and policy."""
from pathlib import Path
import hashlib
import json
from math import isfinite

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
WEIGHTS=ROOT/'model/v19/fast/hf.onnx'
REPORT=ROOT/'docs/v19/fast/hf.json'
POLICY=ROOT/'model/v19/hf/policy.json'


def session(raw):
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=options.inter_op_num_threads=1
    options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(raw, options, providers=['CPUExecutionProvider'])


class Predictor:
    def __init__(self):
        info=json.loads(REPORT.read_text())
        weights=WEIGHTS.read_bytes()
        policy=POLICY.read_bytes()
        if (hashlib.sha256(weights).hexdigest()!=info['sha256']
                or hashlib.sha256(policy).hexdigest()!=info['policy_sha256']):
            raise ValueError('HF model or policy changed')
        self.cutoff=json.loads(policy)['threshold']
        if not .5<=self.cutoff<=.99:
            raise ValueError('threshold')
        self.engine=session(weights)

    def infer(self,g):
        x=np.asarray(g,dtype=np.float32)
        # Invalid or saturated samples fail closed. NaN propagates through max.
        if x.shape!=(80,3) or not np.max(np.abs(x))<=2000:
            raise ValueError('expected finite (80,3) gyro history in deg/s')
        mu,upper,prob=self.engine.run(None,{'raw':x[None]})[0][0].tolist()
        if not (isfinite(mu) and isfinite(upper) and isfinite(prob)):
            raise ValueError('model output')
        return dict(mu=mu,upper=upper,prob=prob,offer=mu<=1.5 and prob>=self.cutoff)
