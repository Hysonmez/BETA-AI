"""Inspect actual ORT node execution. Separate from the unprofiled timing benchmark."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from src.quality11 import ROOT,features,pack,transform
from .score11 import read

def run(engine,folder):
    out=Path(folder)
    out.mkdir()
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    opt.enable_profiling=True
    opt.profile_file_prefix=str(out/'ort')
    providers=['CPUExecutionProvider']
    options=[{}]
    if engine!='cpu':
        path=ROOT/'model'/('quality-'+engine)
        if not list(path.glob('*_net.bin')) or 'TIDLExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('TIDL artifacts or runtime missing')
        providers.insert(0,'TIDLExecutionProvider')
        options.insert(0,dict(artifacts_folder=str(path),debug_level=1))
    model=ROOT/'model/quality11.onnx'
    session=ort.InferenceSession(str(model),sess_options=opt,providers=providers,provider_options=options)
    session.disable_fallback()
    if session.get_providers()[0]!=providers[0]:
        raise RuntimeError('provider fallback')
    with np.load(ROOT/'model/quality11.npz',allow_pickle=False) as p:
        scale=p['scale']
    h=hashlib.sha256()
    rows=[]
    for i in (12,13):
        for ix,t,v,g,_,_ in read(i):
            x=pack(transform(features(v,g),scale))
            h.update(x.tobytes())
            a=session.run(None,{'x':x})[0]
            if a.shape!=(1,4,4,4) or not np.isfinite(a).all():
                raise ValueError('output')
            y=a[0,0].ravel()[:len(t)]
            rows.append(dict(trip=i,ix=ix,pick=int(y.argmin()),score=y.tolist()))
    profile=Path(session.end_profiling())
    raw=json.loads(profile.read_text())
    ops={}
    for e in raw:
        if e.get('cat')!='Node' or not e.get('name','').endswith('_kernel_time'):
            continue
        details=e.get('args',{})
        key=' / '.join((details.get('provider','?'),details.get('op_name','?'),e['name']))
        ops[key]=ops.get(key,0)+1
    res=dict(engine=engine,ort=ort.__version__,model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
             input_sha256=h.hexdigest(),nodes=ops,rows=rows)
    (out/'profile.json').write_text(json.dumps(res,allow_nan=False)+'\n')
    print(engine,len(rows),h.hexdigest(),ops)
    if not any(k.startswith(providers[0]+' / ') and count==len(rows) for k,count in ops.items()):
        raise RuntimeError('Execution provider missing from node trace')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('engine',choices=['cpu','tidl16','tidl8'])
    p.add_argument('folder')
    a=p.parse_args()
    run(a.engine,a.folder)
