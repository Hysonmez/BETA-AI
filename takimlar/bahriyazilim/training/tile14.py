"""Offline throughput only. Disjoint histories share one call, never a model dependency."""
import numpy as np
from src.task import ROOT
N=16

def pack(x):
    a=np.asarray(x,dtype='f')
    if a.shape!=(N,16,4,10) or not np.isfinite(a).all():
        raise ValueError('sixteen independent histories required')
    return np.ascontiguousarray(a.transpose(1,0,2,3).reshape(1,16,4*N,10))

def unpack(y):
    if y.shape!=(1,30,N,1) or not np.isfinite(y).all():
        raise ValueError('invalid output')
    return y[0,:,:,0].T.copy()

def convert():
    import onnx,onnxruntime as ort
    src=ROOT/'model/wave14.onnx'
    dst=ROOT/'model/tile14.onnx'
    m=onnx.load(src)
    del m.graph.value_info[:]
    m.graph.input[0].type.tensor_type.shape.dim[2].dim_value=4*N
    m.graph.output[0].type.tensor_type.shape.dim[2].dim_value=N
    conv=[n for n in m.graph.node if n.op_type=='Conv']
    assert len(conv)==5
    assert [next(a for a in c.attribute if a.name=='kernel_shape').ints[0] for c in conv]==[1,1,1,4,1]
    strides=next(a for a in conv[3].attribute if a.name=='strides')
    strides.ints[:]=[4,4]
    m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
    onnx.checker.check_model(m)
    onnx.save(m,dst)
    a=ort.InferenceSession(str(src))
    b=ort.InferenceSession(str(dst))
    for mode in ('cal','probe'):
        x=np.load(ROOT/'run'/(mode+'14.npy'),allow_pickle=False)
        xx=np.concatenate([pack(u) for u in np.split(x,len(x)//N)])
        ref=np.stack([a.run(None,{'x':u[None]})[0].ravel() for u in x])
        pred=np.concatenate([unpack(b.run(None,{'x':u[None]})[0]) for u in xx])
        np.testing.assert_allclose(pred,ref,rtol=1e-4,atol=1e-4)
        print(mode,xx.shape,np.abs(pred-ref).max())
        np.save(ROOT/'run'/(mode+'tile14.npy'),xx)
if __name__=='__main__':
    convert()
