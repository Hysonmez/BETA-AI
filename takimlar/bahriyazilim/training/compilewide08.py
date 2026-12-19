"""Run inside TI x86 11.0 environment. Only development inputs."""
import os,sys
import numpy as np,onnxruntime as ort
from pathlib import Path
art=Path(sys.argv[1]).resolve()
mode=sys.argv[2]
so=ort.SessionOptions();so.intra_op_num_threads=1
opts=dict(artifacts_folder=str(art),tidl_tools_path=os.environ['TIDL_TOOLS_PATH'])
if mode=='compile':
    art.mkdir(exist_ok=False)
    opts.update({'tensor_bits':int(sys.argv[3]),'debug_level':0,'accuracy_level':1,
          'advanced_options:activation_clipping':0,'advanced_options:weight_clipping':0,'advanced_options:calibration_frames':96,'advanced_options:calibration_iterations':3,
          'advanced_options:c7x_firmware_version':'11_00_00_00'})
    ep='TIDLCompilationProvider'
else:ep='TIDLExecutionProvider'
s=ort.InferenceSession('decision08.onnx',sess_options=so,providers=[ep,'CPUExecutionProvider'],provider_options=[opts,{}])
s.disable_fallback()
print(s.get_providers(),flush=True)
if mode!="compile":assert s.get_providers()[0]==ep
if mode=='compile':
    for x in np.load('calib.npy'):
        s.run(None,{'x':x[None]})
    del s
    assert list(art.glob('*_net.bin'))
else:
    x=np.load('validation.npy')
    out=np.array([s.run(None,{'x':i[None]})[0] for i in x]).reshape(-1,12,4,4)[:,:10,0,0]
    np.save(str(art)+'-pred.npy',out)
    print('Emulator windows',len(out))
