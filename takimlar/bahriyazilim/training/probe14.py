"""Engineering diagnostic. Only development tensors, no task labels."""
from pathlib import Path
import sys,json
import time
import numpy as np
import onnxruntime as ort
from src.model14 import ROOT

def probe(directory,engine):
    net=directory/'model.onnx'
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    args=['CPUExecutionProvider']
    options=[{}]
    if engine!='cpu':
        args.insert(0,'TIDLExecutionProvider')
        options.insert(0,dict(artifacts_folder=str(directory/engine),debug_level=0))
    a=ort.InferenceSession(str(net),sess_options=opt,providers=args,provider_options=options)
    a.disable_fallback()
    if a.get_providers()[0]!=args[0]:
        raise ValueError('fallback')
    x=np.load(directory/'x.npy',allow_pickle=False)
    y=np.load(directory/'y.npy',allow_pickle=False)
    vals=[]
    t=[]
    for i in range(3):
        for v in x:
            begin=time.perf_counter_ns()
            q=a.run(None,{'x':v[None]})[0]
            t.append((time.perf_counter_ns()-begin)/1e6)
            vals.append(q)
    z=np.concatenate(vals).reshape(3,len(x),-1)
    diff=np.abs(z-y.reshape(1,len(x),-1))
    data=dict(name=directory.name,engine=engine,distinct=len(np.unique(z[0],axis=0)),n=len(x),
              mae=float(diff.mean()),max=float(diff.max()),msec=float(np.median(t[len(x):])),
              stable=bool(np.array_equal(z[0],z[-1])),first=z[0,0,:4].tolist())
    print(json.dumps(data),flush=True)
if __name__=='__main__':
    probe(Path(sys.argv[1]).resolve(),sys.argv[2])
