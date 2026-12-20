"""Fold pairs of adjacent time steps into channels. Same trained filters, unit stride."""
import onnx
import numpy as np
from onnx import numpy_helper

def fold(x):
    return np.ascontiguousarray(x.reshape(-1,8,4,10,2).transpose(0,1,4,2,3).reshape(-1,16,4,10))

def convert(m):
    layer=m.graph.node[0]
    assert layer.op_type=='Conv'
    w=next(v for v in m.graph.initializer if v.name==layer.input[1])
    a=numpy_helper.to_array(w)
    assert a.shape==(24,8,1,5)
    c=np.zeros((24,16,1,3),dtype=a.dtype)
    c[:,::2]=a[...,::2]
    c[:,1::2,:,:2]=a[...,1::2]
    w.CopyFrom(numpy_helper.from_array(c,w.name))
    dims=m.graph.input[0].type.tensor_type.shape.dim
    dims[1].dim_value=16
    dims[3].dim_value=10
    for arg in layer.attribute:
        if arg.name=='strides':
            arg.ints[:]=[1,1]
        if arg.name=='kernel_shape':
            arg.ints[:]=[1,3]
    return onnx.shape_inference.infer_shapes(m,strict_mode=True)

