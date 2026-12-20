"""Calibrate all 16 cells, with training-only activation and score extremes."""
import numpy as np
import onnx
from onnx import numpy_helper
from .fit11 import dataset
from src.task import ROOT
from src.quality11 import pack

def main():
    x,scale,_,_=dataset()
    with np.load(ROOT/'model/quality11.npz') as z:
        np.testing.assert_allclose(z['scale'],scale,rtol=1e-5)
    model=onnx.load(ROOT/'model/quality11.onnx')
    params={p.name:numpy_helper.to_array(p) for p in model.graph.initializer}
    out=x*16
    extrema=[]
    for op in model.graph.node:
        if op.op_type=='Conv':
            w,b=(params[k] for k in op.input[1:])
            out=out@w[:,:,0,0].T+b
            extrema.extend([out.argmin(0),out.argmax(0)])
        elif op.op_type=='Relu':
            out=np.maximum(out,0)
        else:
            raise ValueError('unsupported layer')
    keys=np.unique(np.concatenate(extrema))
    # The compiler still sees 96 invocations. Maximise distinct training candidates.
    order=out[:,0].argsort()
    idx=np.concatenate([keys,order[np.linspace(0,len(x)-1,96*16-len(keys),dtype=int)]])
    np.random.default_rng(1100).shuffle(idx)
    np.save(ROOT/'run/cal11.npy',np.stack([pack(x[z])[0] for z in idx.reshape(96,16)]))

if __name__=='__main__':
    main()
