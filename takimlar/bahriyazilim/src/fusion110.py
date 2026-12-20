"""Fixed-size, float64 CPU port of the default V1.9 fusion forecast."""
import hashlib
import json
import numpy as np
import onnxruntime as ort
from .fusion19 import ROOT, WEIGHTS

MODEL = ROOT/'model/v110/margin'


class Forecast:
    def __init__(self):
        info = json.loads((MODEL/'manifest.json').read_text())
        data = (MODEL/'margin.onnx').read_bytes()
        if (hashlib.sha256(data).hexdigest()!=info['sha256']
                or hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()!=info['source_sha256']):
            raise ValueError('fusion parameters changed')
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self.engine = ort.InferenceSession(data,opt,providers=['CPUExecutionProvider'])

    def __call__(self,g,z):
        g = np.asarray(g,dtype=np.float64)
        z = np.asarray(z,dtype=np.float64)
        if (g.shape!=(1,20,3) or z.shape!=(1,2,31) or
                not np.max(np.abs(g))<=1000 or not np.isfinite(z).all()
                or z[:,:,:10].min()<0):
            raise ValueError('invalid observations')
        out = self.engine.run(None,{'g':g,'z':z})[0]
        if out.shape!=(9,) or not np.isfinite(out).all():
            raise ValueError('invalid fusion output')
        return out
