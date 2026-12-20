"""Recreate V1.4 probes, and extend training-only calibration with extreme activations."""
from pathlib import Path
import argparse

import numpy as np
import onnxruntime as ort

from training.fit14 import batches
from src.model14 import encode


def values(ids):
    raw = [batches(k)[0] for k in ids]
    return np.concatenate(raw), [len(a) for a in raw]


def prepare(root):
    root = Path(root)
    root.mkdir(parents=True,exist_ok=False)
    fit,n = values([0,1,2,6,7,8,9])
    dev,_ = values([3,10,11])
    rng = np.random.default_rng(1414)
    k = sum(n[:3])
    ix = np.r_[rng.choice(k,48,replace=False),rng.choice(np.arange(k,len(fit)),48,replace=False)]
    base = encode(fit[rng.permutation(ix)])[0]
    probe = encode(dev[np.linspace(0,len(dev)-1,128,dtype=int)])[0]
    np.save(root/'cal14.npy', base)
    np.save(root/'probe14.npy',probe)
    # Score only training rows. Include high and low examples per head,
    # not future labels or any validation windows.
    cfg=ort.SessionOptions()
    cfg.intra_op_num_threads=cfg.inter_op_num_threads=1
    s=ort.InferenceSession('model/wave14.onnx',sess_options=cfg,providers=['CPUExecutionProvider'])
    xs=[]
    for i in range(0,len(fit),2048):
        a=encode(fit[i:i+2048])[0]
        ys=np.stack([s.run(None,{'x':row[None]})[0].ravel() for row in a])
        xs.append(np.column_stack((ys,a.reshape(len(a),-1).min(1),a.reshape(len(a),-1).max(1))))
    scores=np.concatenate(xs)
    ordered=np.argsort(scores,axis=0,kind='stable')
    seen=dict.fromkeys(np.stack([ordered[:64],ordered[-64:][::-1]],axis=1).ravel().tolist())
    extremes=encode(fit[np.asarray(list(seen)[:96])])[0]
    expanded=np.concatenate([base,extremes])
    np.save(root/'range.npy',expanded)
    print('FIT',len(fit),'calibration',base.shape,'expanded',expanded.shape,'development',probe.shape)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root')
    prepare(**vars(p.parse_args()))
