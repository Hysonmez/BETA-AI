from pathlib import Path as P
import sys,json,shutil,copy
import onnx,onnxruntime as ort,numpy as np
from onnx import helper as H,numpy_helper as NH

def rewrite(src):
 m=copy.deepcopy(src);g=m.graph
 init={v.name:v for v in g.initializer}
 shapes={v.name:[a.dim_value for a in v.type.tensor_type.shape.dim] for v in [*g.input,*g.output,*g.value_info]}
 nodes=[];counts=[0,0]
 for n in g.node:
  attr={a.name:H.get_attribute_value(a) for a in n.attribute}
  if n.op_type not in ['ConvTranspose','MaxPool']:
   nodes.append(n);continue
  x=n.input[0];y=n.output[0];tmp=y+'_seg08'
  shape=shapes[x]
  if len(shape)!=4 or min(shape)<=0 or attr.get('auto_pad',b'NOTSET')!=b'NOTSET' or attr.get('dilations',[1,1])!=[1,1]:raise ValueError(n.name)
  if n.op_type=='MaxPool':
   if len(n.output)!=1 or attr.get('kernel_shape')!=[5,5] or attr.get('strides',[1,1])!=[1,1] or attr.get('pads')!=[2]*4 or shape!=shapes[y]:raise ValueError(n.name)
   for j,(a,b) in enumerate([(x,tmp),(tmp,y)]):
    nodes.append(H.make_node('MaxPool',[a],[b],name=n.name+'_p'+str(j),kernel_shape=[3,3],pads=[1]*4,strides=[1,1]))
   counts[0]+=1
  else:
   if attr.get('strides')!=[2,2] or any(attr.get('pads',[])) or any(attr.get('output_padding',[])) or attr.get('group',1)!=1:raise ValueError(n.name)
   w=NH.to_array(init[n.input[1]])
   ci,co,h,k=w.shape
   if (h,k)!=(2,2) or shapes[y]!=[shape[0],co,2*shape[2],2*shape[3]]:raise ValueError(w.shape)
   # DCR channels ordered as (dy, dx, output channel).
   weights=w.transpose(2,3,1,0).reshape(4*co,ci,1,1).copy()
   inp=[x,tmp+'_w'];g.initializer.append(NH.from_array(weights,inp[1]))
   if len(n.input)>2 and n.input[2]:
    inp.append(tmp+'_b');g.initializer.append(NH.from_array(np.tile(NH.to_array(init[n.input[2]]),4),inp[-1]))
   nodes.append(H.make_node('Conv',inp,[tmp],name=n.name+'_proj',kernel_shape=[1,1],strides=[1,1],pads=[0]*4))
   nodes.append(H.make_node('DepthToSpace',[tmp],[y],name=n.name+'_dcr',blocksize=2,mode='DCR'))
   shape=[shape[0],4*co,*shape[2:]];counts[1]+=1
  g.value_info.append(H.make_tensor_value_info(tmp,1,shape))
 used={v for n in nodes for v in n.input}
 vals=[v for v in g.initializer if v.name in used]
 del g.initializer[:];g.initializer.extend(vals)
 del g.node[:];g.node.extend(nodes)
 onnx.checker.check_model(m,full_check=True)
 return m,counts

def verify(src,m,arr):
 opt=ort.SessionOptions();opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL;opt.intra_op_num_threads=3
 a,b=[ort.InferenceSession(v.SerializeToString(),sess_options=opt,providers=['CPUExecutionProvider']) for v in (src,m)]
 err=[]
 for x in arr:
  p=a.run(None,{'rgb':x});q=b.run(None,{'rgb':x})
  for u,v in zip(p,q):
   np.testing.assert_allclose(u,v,atol=2e-4,rtol=1e-4,equal_nan=False)
  err.append([float(abs(u-v).max()) for u,v in zip(p,q)])
 return np.max(err,axis=0).tolist()

