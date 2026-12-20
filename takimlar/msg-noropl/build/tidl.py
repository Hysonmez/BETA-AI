from pathlib import Path as P
import os,sys,json,shutil,time,zipfile,hashlib,traceback,faulthandler
import numpy as np
D=P('quant').resolve(); O=P('out').resolve()
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False))
def check(b,m):
 if not b:raise ValueError(str(m))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pack(src,dst):
 files=[src/'allowedNode.txt',src/'onnxrtMetaData.txt',*src.glob('subgraph_*_tidl_net.bin'),*src.glob('subgraph_*_tidl_io_1.bin')]
 check(len(files)>=4 and all(f.is_file() and f.stat().st_size>0 for f in files),src)
 dst.mkdir(parents=True,exist_ok=True)
 for f in files:shutil.copyfile(f,dst/f.name)
def inputs(fd=False,n=224):
 a=np.load(D/f'x{n}.npy',mmap_mode='r')
 def x(i):
  v=a[i].astype('f4')/255
  if not fd:v=(v-np.array([.485,.456,.406],'f4'))/np.array([.229,.224,.225],'f4')
  return v.transpose(2,0,1)[None].copy()
 return len(a),x
def session(model,art=None,core=1,comp=None):
 import onnxruntime as ort
 so=ort.SessionOptions();so.inter_op_num_threads=1;so.intra_op_num_threads=1 if art or comp else 3
 so.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
 for k in ['inter','intra']:so.add_session_config_entry('session.'+k+'_op.allow_spinning','0')
 ps=['CPUExecutionProvider'];opts=[{}]
 if art or comp:
  ps.insert(0,'TIDLCompilationProvider' if comp else 'TIDLExecutionProvider')
  opts.insert(0,comp or dict(artifacts_folder=str(art),core_number=str(core),debug_level='0'))
 print('OPEN',model,ps[0],art)
 s=ort.InferenceSession(str(model),sess_options=so,providers=ps,provider_options=opts)
 s.disable_fallback();pr=s.get_providers()
 check(ps[0] in pr or (comp and 'TIDLExecutionProvider' in pr),pr)
 return s
def run(s,v):
 if isinstance(v,np.ndarray):v={s.get_inputs()[0].name:v}
 y=s.run(None,{k.name:v[k.name] for k in s.get_inputs()})
 return {k.name:a.copy() for k,a in zip(s.get_outputs(),y)}
def single(v):
 check(len(v)==1,list(v));return next(iter(v.values()))
def ids(p):
 t=list(map(int,(p/'allowedNode.txt').read_text().split()));j=1;nodes=[]
 if not t or t[0]<=0:raise ValueError('TIDL 0 alt grafik üretti. compile.log dosyasına bakın.')
 for _ in range(t[0]):
  n=t[j];nodes+=t[j+1:j+n+1];j+=n+1
 check(j==len(t) and len(nodes)==len(set(nodes))>0,p)
 return sorted(nodes)
path=D/'fd.onnx';art=P('art').resolve();arr=np.load(D/'input.npy')
if sys.argv[1]=='compile':
 art.mkdir()
 opt=dict(tidl_tools_path=os.environ['TIDL_TOOLS_PATH'],artifacts_folder=str(art),tensor_bits='16',accuracy_level='0',debug_level='1',max_num_subgraphs='16')
 for k,v in dict(calibration_frames=8,calibration_iterations=1,c7x_firmware_version='11_00_00_00',num_cores=1,inference_mode=0).items():opt['advanced_options:'+k]=str(v)
 s=session(path,comp=opt)
 for i in range(8):run(s,arr[i]);print('CAL',i)
 del s
 nodes=ids(art);save(P('partition.json'),dict(total=read(P('meta.json'))['nodes'],offloaded=len(nodes),ids=nodes))
 pack(art,P('seg/fd'));shutil.copyfile(path,'seg/fd.onnx')
else:
 import onnxruntime as ort
 o=ort.SessionOptions();o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL;o.intra_op_num_threads=1
 s=ort.InferenceSession(str(path),sess_options=o,providers=['TIDLExecutionProvider','CPUExecutionProvider'],provider_options=[dict(tidl_tools_path=os.environ['TIDL_TOOLS_PATH'],artifacts_folder=str(art),core_number='1',debug_level='0'),{}])
 s.disable_fallback();check(s.get_providers()[0]=='TIDLExecutionProvider','EP')
 c=session(path);errors=[]
 for j,x in enumerate(arr[8:]):
  a=s.run(None,{'rgb':x});b=c.run(None,{'rgb':x})
  np.savez('pair%d.npz'%j,**{'t'+str(i):u for i,u in enumerate(a)},**{'f'+str(i):u for i,u in enumerate(b)})
  errors.append([float(np.linalg.norm(u-v)/max(np.linalg.norm(v),1e-6)) for u,v in zip(a,b)])
 save(P('emulation.json'),dict(relative_l2=errors,passed=bool(np.max(errors)<.25)))
 check(np.max(errors)<.25,'TIDL deviation')
