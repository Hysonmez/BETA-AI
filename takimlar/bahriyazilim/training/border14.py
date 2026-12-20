"""Compatibility experiment: enlarge the output grid at bottom/right only.
The only valid forecasting location is (0,0). Count all additional work as cost.
"""
from pathlib import Path
import numpy as np
from src.task import ROOT

def border(x):
    return np.pad(x,((0,0),(0,0),(0,3),(0,3)))

def convert():
    import onnx,onnxruntime as ort
    src=ROOT/'model/wave14.onnx'
    dst=ROOT/'model/border14.onnx'
    m=onnx.load(src)
    del m.graph.value_info[:]
    def hw(value,h,w):
        dims=value.type.tensor_type.shape.dim
        dims[2].dim_value=h
        dims[3].dim_value=w
    hw(m.graph.input[0],7,13)
    hw(m.graph.output[0],4,4)
    m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
    onnx.checker.check_model(m)
    onnx.save(m,dst)
    a=ort.InferenceSession(str(src))
    b=ort.InferenceSession(str(dst))
    for mode in ('cal','probe'):
        x=np.load(ROOT/'run'/(mode+'14.npy'),allow_pickle=False)
        xx=border(x)
        ref=np.stack([a.run(None,{'x':u[None]})[0].ravel() for u in x])
        pred=np.stack([b.run(None,{'x':u[None]})[0][0,:,0,0] for u in xx])
        np.testing.assert_allclose(pred,ref,rtol=1e-4,atol=1e-4)
        print(mode,xx.shape,np.abs(pred-ref).max())
        np.save(ROOT/'run'/(mode+'border14.npy'),xx)
if __name__=='__main__':
    convert()
