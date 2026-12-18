"""Export PyTorch parameters as a fixed ONNX graph. Check PyTorch parity."""
from pathlib import Path
import sys
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh, TensorProto as tp
root=Path(__file__).resolve().parents[1]
w=np.load(sys.argv[1],allow_pickle=False)
nodes=[]
weights=[]
x='x'
for i in range(0,9,2):
    k=3 if i<8 else 1
    a,b=f'w{i}',f'b{i}'
    weights.extend((nh.from_array(w[f'{i}.weight'],a),nh.from_array(w[f'{i}.bias'],b)))
    y=f'conv{i}' if i<8 else 'logits'
    nodes.append(h.make_node('Conv',[x,a,b],[y],name=f'C{i}',kernel_shape=[k,k],pads=[k//2]*4))
    if i<8:
        x=f'r{i}'
        nodes.append(h.make_node('Relu',[y],[x],name=f'R{i}'))
g=h.make_graph(nodes,'AQUA-Net',[h.make_tensor_value_info('x',tp.FLOAT,[1,6,192,10])],
               [h.make_tensor_value_info('logits',tp.FLOAT,[1,1,192,10])],weights)
m=onnx.shape_inference.infer_shapes(h.make_model(g,opset_imports=[h.make_opsetid('',13)],ir_version=8))
onnx.checker.check_model(m)
net=ort.InferenceSession(m.SerializeToString(),providers=['CPUExecutionProvider'])
out=np.concatenate([net.run(None,{'x':v[None]})[0] for v in w['x']])
error=np.abs(out-w['out']).max()
print('max_abs',error)
if not error<1e-4: raise ValueError('ONNX farklı')
onnx.save(m,Path(sys.argv[2]) if len(sys.argv)>2 else root/'model/aquanet.onnx')
