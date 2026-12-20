# MSG-NöroPL, 2026-12-20. YOLO11 raw outputs and static TIDL graph.
import sys,types,torch,onnx,hashlib,numpy as np,json
from pathlib import Path as P
from ultralytics import YOLO
from static_graph import fix
from rewrite import rewrite,verify
pt=P(sys.argv[1])
arr=np.load(sys.argv[2],allow_pickle=False)
if arr.shape[:3]!=(16,1,3) or arr.dtype!=np.float32:raise ValueError(arr.shape)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if sha(pt)!='55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152':raise ValueError('n ağırlığı uyuşmuyor')
model=YOLO(str(pt)).model.cpu().float().eval().fuse()
def raw(self,x):
 return tuple(torch.cat((self.cv2[j](v),self.cv3[j](v),self.cv4[j](v)),1) for j,v in enumerate(x))+(self.proto(x[0]),)
head=model.model[-1];head.forward=types.MethodType(raw,head)

q=P('quant');q.mkdir()
x=torch.from_numpy(arr[0])
path=q/'fd.onnx'
with torch.no_grad():
 expected=model(x)
 torch.onnx.export(model,x,str(path),opset_version=13,input_names=['rgb'],output_names=['p3','p4','p5','proto'],do_constant_folding=True)
graph=onnx.load(str(path));onnx.checker.check_model(graph)

static,_=fix(graph,arr)
final,counts=rewrite(static)
if counts!=[3,1]:raise ValueError(counts)
verify(static,final,arr)
onnx.save(final,str(path))
np.save(q/'input.npy',arr)
P('meta.json').write_text(json.dumps(dict(width=arr.shape[-1],nodes=len(final.graph.node))))
