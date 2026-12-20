"""TI x86 11.0 offline compilation and validation, in an isolated working directory."""
import os,sys
from pathlib import Path
import numpy as np
import onnxruntime as ort

bits=int(sys.argv[1])
mode=sys.argv[2]
if bits not in (8,16) or mode not in ('compile','compare'):
    raise ValueError('invalid request')
art=Path(f'border14-tidl{bits}').resolve()
opt=ort.SessionOptions()
opt.intra_op_num_threads=1
args=dict(artifacts_folder=str(art),tidl_tools_path=os.environ['TIDL_TOOLS_PATH'], debug_level=0)
if mode=='compile':
    art.mkdir(exist_ok=False)
    args.update({'tensor_bits':bits,'accuracy_level':1,
      'advanced_options:activation_clipping':0,'advanced_options:weight_clipping':0,
      'advanced_options:calibration_frames':96,'advanced_options:calibration_iterations':3,
      'advanced_options:c7x_firmware_version':'11_00_00_00'})
    ep='TIDLCompilationProvider'
else:
    ep='TIDLExecutionProvider'
session=ort.InferenceSession('border14.onnx',sess_options=opt,
                providers=[ep,'CPUExecutionProvider'],provider_options=[args,{}])
session.disable_fallback()
print('Providers',session.get_providers(),flush=True)
if session.get_providers()[0]!='TIDLExecutionProvider':
    raise RuntimeError('provider fallback')
if mode=='compile':
    for x in np.load('calborder14.npy',allow_pickle=False):
        session.run(None,{'x':x[None]})
    del session
    if not list(art.glob('*_net.bin')):
        raise RuntimeError('no offload')
else:
    for f in sorted(Path('.').glob('probe-*.npy')):
        x=np.load(f,allow_pickle=False)
        out=np.stack([session.run(None,{'x':a[None]})[0].ravel() for a in x])
        if out.shape!=(len(x),480) or not np.isfinite(out).all():
            raise ValueError('invalid scores')
        np.save(f'sim{bits}-'+f.name[6:],out)
        print('Emulator',f,len(x))
