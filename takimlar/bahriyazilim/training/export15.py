"""ONNX export of the best dev epoch. Check batches and single inputs on CPU."""
from pathlib import Path
import argparse,json,hashlib
import torch,onnx,onnxruntime as ort
import numpy as np
from src.input15 import features
from .fit15 import ROOT,STEPS,NAMES,build

def export(tag,src):
    info=json.loads((src/f'{tag}.json').read_text())
    w=info['seconds']*10
    name=info['name']
    assert tag==f'{name}-{w//10}s' and w in STEPS
    net=build(name,w)
    with np.load(src/(tag+'.npz'),allow_pickle=False) as weights:
        net.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights.files})
    net.eval()
    xs=[]
    for f in sorted((ROOT/'data/v15').glob('dev-*.npz')):
        with np.load(f,allow_pickle=False) as a:
            g=a['g'][:,80-w:80]
            xs.extend(g[np.linspace(0,len(g)-1,32,dtype=int)])
    x=features(np.asarray(xs),'gru' if name=='gru96' else 'cnn')[0]
    t=torch.from_numpy(x)
    out=ROOT/'model/v15'/f'{tag}.onnx'
    torch.onnx.export(net,t[:1],out,opset_version=13,input_names=['x'],output_names=['raw'],
        dynamic_axes={'x':{0:'batch'},'raw':{0:'batch'}},dynamo=False)
    onnx.checker.check_model(str(out))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    engine=ort.InferenceSession(str(out),sess_options=opts,providers=['CPUExecutionProvider'])
    with torch.no_grad():
        reference=net(t).numpy()
    single=np.vstack([engine.run(None,{'x':row[None]})[0] for row in x])
    batch=engine.run(None,{'x':x})[0]
    for test in (batch,single):
        np.testing.assert_allclose(test,reference,atol=.0002,rtol=.0001)
        if np.unique(test,axis=0).shape[0]<2:raise RuntimeError('constant output')
    info['onnx']=dict(inputs=len(t),distinct=len(np.unique(single,axis=0)),runtime=ort.__version__,
        sha256=hashlib.sha256(out.read_bytes()).hexdigest(),bytes=out.stat().st_size,
        max_error=max(float(abs(reference-v).max()) for v in (single,batch)))
    (ROOT/'docs/v15'/f'{tag}.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(tag,info['onnx']['distinct'],info['onnx']['max_error'],flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    p=argparse.ArgumentParser()
    p.add_argument('--src',type=Path,default=ROOT/'run/fit15')
    p.add_argument('--ready',action='store_true')
    a=p.parse_args()
    for w in STEPS:
        for name in NAMES:
            tag=f'{name}-{w//10}s'
            if a.ready and (not (a.src/(tag+'.json')).exists() or (ROOT/'docs/v15'/f'{tag}.json').exists()):continue
            export(tag,a.src)
