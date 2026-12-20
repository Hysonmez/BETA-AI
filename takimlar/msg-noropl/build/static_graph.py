from pathlib import Path as P
import sys,os,shutil,json,collections,copy
import numpy as np
import onnx,onnxruntime as ort
from onnx import helper as H,numpy_helper as NH

def session(m):
 opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
 opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
 return ort.InferenceSession(m.SerializeToString(),sess_options=opt,providers=['CPUExecutionProvider'])

def setinfo(v,t,shape):
 v.type.CopyFrom(H.make_tensor_type_proto(t,list(shape)))

def fix(original,arr):
 m=copy.deepcopy(original);g=m.graph
 x,=g.input;name=x.name
 print('Input',name,'shape',arr.shape[1:])
 setinfo(x,onnx.TensorProto.FLOAT,arr.shape[1:])
 outs=[o.name for o in g.output]
 del g.value_info[:]
 probe=copy.deepcopy(m)
 allnames=[v for n in g.node for v in n.output if v]
 del probe.graph.output[:]
 for v in allnames:
  probe.graph.output.add().name=v
 s=session(probe)
 values=dict(zip(allnames,s.run(None,{name:arr[0]})))
 del s,probe
 # In a fixed-shape network Shape and its constant-only descendants are static.
 fixed={v.name for v in g.initializer}
 keep=[];folded=collections.Counter()
 for n in g.node:
  if n.op_type in ('Shape','Constant') or (n.op_type in ('Gather','Add','Sub','Mul','Div','Slice','Concat','Unsqueeze','Squeeze','Cast','Reshape','Transpose','Expand','Range','ConstantOfShape') and all(not v or v in fixed for v in n.input)):
   for v in n.output:
    if v:
     fixed.add(v);g.initializer.append(NH.from_array(values[v],name=v))
   folded[n.op_type]+=1
  else:keep.append(n)
 needed=set(outs);live=[]
 for n in reversed(keep):
  if needed.intersection(n.output):
   live.append(n);needed.update(n.input)
 del g.node[:];g.node.extend(reversed(live))
 init=[v for v in g.initializer if v.name in needed]
 del g.initializer[:];g.initializer.extend(init)
 for n in g.node:
  for v in n.output:
   if not v:continue
   a=values[v];t=H.np_dtype_to_tensor_dtype(a.dtype)
   if not a.size or a.ndim==0:raise ValueError(('empty/scalar',v,a.shape))
   if v in outs:setinfo(g.output[outs.index(v)],t,a.shape)
   else:g.value_info.append(H.make_tensor_value_info(v,t,list(a.shape)))
 del values
 onnx.checker.check_model(m,full_check=True)
 before=session(original);after=session(m)
 if [v.name for v in after.get_outputs()]!=outs:raise ValueError('output order')
 errors=[]
 for f in arr:
  a=before.run(None,{name:f});b=after.run(None,{name:f})
  for u,v in zip(a,b):
   if not np.isfinite(v).all():raise ValueError('NaN')
   np.testing.assert_allclose(u,v,atol=2e-4,rtol=1e-4,equal_nan=False)
  errors.append([float(np.max(abs(u-v))) for u,v in zip(a,b)])
 return m,dict(original_nodes=len(original.graph.node),nodes=len(g.node),folded=dict(folded),intermediates=len(g.value_info),max_abs=np.max(errors,axis=0).tolist(),samples=len(arr),ops=dict(collections.Counter(n.op_type for n in g.node)))

