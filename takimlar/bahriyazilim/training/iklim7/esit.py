"""Equivalent ONNX operators; no update to trained weights."""
import numpy as np, onnx
from onnx import helper as H, numpy_helper as N
def esit(net,kind):
    w,b,c,d=[N.to_array(a) for a in net.graph.initializer]
    if kind=='conv':
        # Distribute each output weight over all eight valid temporal positions.
        c=np.repeat(c[:,:,None,None]/8,8,axis=3)
        ops=list(net.graph.node[:2])+[H.make_node('Conv',['r','c','d'],['z'],kernel_shape=[1,8]),H.make_node('Flatten',['z'],['y'],axis=1)]
    elif kind=='dense':
        # Unroll valid convolution, retaining its sparsity and weight sharing.
        u=np.zeros((12,8,2,10),dtype='float32')
        for i in range(8): u[:,i,:,i:i+3]=w[:,:,0,:]
        w=u.reshape(96,20)
        b=np.repeat(b,8)
        c=np.repeat(c/8,8,axis=1)
        ops=[H.make_node('Flatten',['x'],['h'],axis=1),H.make_node('Gemm',['h','w','b'],['a'],transB=1),H.make_node('Relu',['a'],['r']),H.make_node('Gemm',['r','c','d'],['y'],transB=1)]
    elif kind=='original': return net
    else: raise ValueError(kind)
    init=[N.from_array(x,name=k) for k,x in zip('wbcd',[w,b,c,d])]
    g=H.make_graph(ops,'bahrirota-'+kind,list(net.graph.input),list(net.graph.output),init)
    new=H.make_model(g,opset_imports=[H.make_opsetid('',13)],ir_version=8)
    onnx.checker.check_model(new)
    return new
