"""Compile and numerically compare on TI's x86 simulator, no board timings."""
import os,sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
if '--cift' in sys.argv:
    from cift_egit import samples
else:
    from cnn import samples
root=Path(__file__).resolve().parents[1]
net=str(root/'model'/('cift.onnx' if '--cift' in sys.argv else 'aquanet.onnx'))
art=Path(sys.argv[1]).resolve()

bits=int(sys.argv[2])
opts={'artifacts_folder':str(art),'tidl_tools_path':os.environ['TIDL_TOOLS_PATH'],
      'tensor_bits':bits,'accuracy_level':1,'debug_level':0,
      'advanced_options:calibration_frames':40,'advanced_options:calibration_iterations':3,
      'advanced_options:c7x_firmware_version':'11_00_00_00'}
def session(provider,options):
    so=ort.SessionOptions()
    so.intra_op_num_threads=1
    s=ort.InferenceSession(net,sess_options=so,providers=[provider,'CPUExecutionProvider'],
                           provider_options=[options,{}])
    s.disable_fallback()
    print('session',s.get_providers(),flush=True)
    if provider=='TIDLExecutionProvider' and s.get_providers()[0]!=provider: raise RuntimeError(provider)
    return s
if '--compare' not in sys.argv:
    art.mkdir(exist_ok=False)
    s=session('TIDLCompilationProvider',opts)
    for a,_ in samples(40,371):
        s.run(None,{'x':a[None]})
    del s
    assert list(art.glob('*_net.bin'))
    print('Compiled',bits,flush=True)
    sys.exit(0)
s=session('TIDLExecutionProvider',{k:opts[k] for k in ['artifacts_folder','tidl_tools_path']})
so=ort.SessionOptions()
so.intra_op_num_threads=so.inter_op_num_threads=1
c=ort.InferenceSession(net,sess_options=so,providers=['CPUExecutionProvider'])
pairs=[]
for a,_ in samples(60,842):
    pairs.append([v.run(None,{'x':a[None]})[0] for v in (c,s)])
y,z=np.array(pairs).squeeze((2,3)).transpose(1,0,2,3)
mask=y.max(1)>0
print('Logit MAE',np.mean(abs(y-z)), 'positive strips',int(mask.sum()),
      'argmax within 1',np.mean((abs(y.argmax(1)-z.argmax(1))<=1)[mask]))
np.savez(art.parent/'eslik.npz',cpu=y,tidl=z)
