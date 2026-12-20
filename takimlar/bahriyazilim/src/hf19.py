"""Full-lead 100 Hz gyro specialist. Feed exactly 80 past XYZ samples in deg/s."""
from pathlib import Path
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'model/v19/hf'
DOC = ROOT / 'docs/v19/hf'
SEEDS = (1901, 1902)
LIMIT = 1.5


def basis():
    # FIR projections of the last twelve 50 ms means to the target centre.
    # Ridge shrinks unidentifiable oscillations. Fixed nominal sample clock.
    t = np.arange(-11, 1)*.05
    out = []
    for f in (.5, 1., 1.5):
        phase = 2*np.pi*f*np.r_[t, .175]
        a = np.stack((np.ones(13), np.cos(phase), np.sin(phase)), 1)
        b = a[:-1]
        out.append(a[-1]@np.linalg.solve(b.T@b+np.diag([.12,.4,.4]), b.T))
    return np.stack(out).astype('f')


FIR = basis()


def encode(batch):
    v = np.asarray(batch, dtype='f')
    if (v.ndim != 3 or not len(v) or v.shape[1:] != (80,3)
            or not np.isfinite(v).all() or np.max(np.abs(v)) > 2000):
        raise ValueError('expected finite (n,80,3) gyro history in deg/s')
    s = np.sqrt(.04+np.square(v).sum(2).mean(1))[:,None]
    a = (v/s[:, :, None]).reshape(-1,16,5,3)
    m = a.mean(2)
    # Difference between the last two and first two sample means, centres 30 ms apart.
    slope = a[:,:,3:].mean(2)-a[:,:,:2].mean(2)
    # Residual to the straight-line trend, for distinguishing noise from rotation.
    residual = a-m[:,:,None]-(slope/3)[:,:,None]*np.arange(-2,3,dtype='f')[None,None,:,None]
    noise = np.sqrt(np.square(residual).sum(3).mean(2))
    vectors = np.concatenate([m, 2*slope, FIR@m[:,4:]],1)
    mag = np.sqrt((vectors*vectors).sum(2))
    features = np.concatenate([vectors.reshape(len(v),-1), mag, 4*noise, np.log(s)],1)
    return np.ascontiguousarray(features.clip(-10,10), dtype='f'), s[:,0]


def accept(mu, upper, prob, cutoff):
    if cutoff is None:
        return (upper <= LIMIT) & (prob >= .90)
    return (mu <= LIMIT) & (prob >= cutoff)


class Predictor:
    def __init__(self, folder=MODEL):
        import onnxruntime as ort
        cfg = json.loads((folder/'policy.json').read_text())
        self.cutoff = cfg['threshold']
        if self.cutoff is not None and not .5 <= self.cutoff <= .99:
            raise ValueError('threshold')
        self.seeds = SEEDS + ((1903,1904) if '1903' in cfg['sha256'] else ())
        if set(cfg['sha256']) != set(map(str,self.seeds)):
            raise ValueError('incomplete model list')
        self.engines = []
        op = ort.SessionOptions()
        op.intra_op_num_threads = op.inter_op_num_threads = 1
        for seed in self.seeds:
            raw = (folder/f'{seed}.onnx').read_bytes()
            if hashlib.sha256(raw).hexdigest() != cfg['sha256'][str(seed)]:
                raise ValueError('model checksum')
            self.engines.append(ort.InferenceSession(raw, op, providers=['CPUExecutionProvider']))

    def batch(self, g):
        x, scale = encode(g)
        z = np.stack([m.run(None, {'x':x})[0] for m in self.engines])
        if z.shape != (len(self.seeds),len(x),15) or not np.isfinite(z).all():
            raise ValueError('model output')
        a = z.astype('d')
        estimates = scale[None,:,None]*np.expm1(a[:,:,:2].clip(0,8))
        mu, upper = estimates.mean(0).T
        prob = (1/(1+np.exp(-a[:,:,2].clip(-25,25)))).mean(0)
        offer = accept(mu,upper,prob,self.cutoff)
        if self.cutoff is None and len(self.seeds)==4:
            last = np.sqrt(np.square(np.asarray(g,dtype='d')[:,-10:]).sum(2).mean(1))
            offer &= (last<=LIMIT) & (estimates[:,:,1].max(0)<=LIMIT)
        return dict(mu=mu, upper=upper, prob=prob, offer=offer)

    def infer(self, g):
        return {k:v[0].item() for k,v in self.batch(np.asarray(g)[None]).items()}
