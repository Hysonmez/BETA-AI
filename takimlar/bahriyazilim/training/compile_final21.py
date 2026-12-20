"""Offline TI tools 11.0. Only the frozen, original ONNX is allowed."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np

SHA="0996cfa50687131326459dc0488281583ba478d404592402c6b2436f691de85c"


def prepare(folder,out):
    from .fit_high17 import source
    from src.refine110 import ROOT
    out.mkdir(parents=True,exist_ok=False)
    original=(ROOT/'model/v20/transition.onnx').read_bytes()
    if hashlib.sha256(original).hexdigest()!=SHA:
        raise RuntimeError('model mismatch')
    (out/'transition.onnx').write_bytes(original)
    windows=[]
    for i in range(6,10):
        t,x=source(folder,i,1)
        starts=np.linspace(int(len(t)*.8),len(t)-200,24,dtype=int)
        windows.extend(x[j:j+200] for j in starts)
    np.save(out/'cal.npy',np.array(windows,dtype='f'))
    (out/'compile.py').write_bytes(Path(__file__).read_bytes())


def build(bits,emulate):
    import onnxruntime as ort
    if hashlib.sha256(Path('transition.onnx').read_bytes()).hexdigest()!=SHA:
        raise RuntimeError('model mismatch')
    path=Path('tidl%d'%bits).resolve()
    ep='TIDLExecutionProvider' if emulate else 'TIDLCompilationProvider'
    cfg=dict(artifacts_folder=str(path),tidl_tools_path=os.environ['TIDL_TOOLS_PATH'],debug_level=0)
    x=np.load('cal.npy',allow_pickle=False)
    if not emulate:
        path.mkdir(exist_ok=False)
        cfg.update({'tensor_bits':bits,'accuracy_level':1,
             'advanced_options:activation_clipping':0,'advanced_options:weight_clipping':0,
             'advanced_options:calibration_frames':len(x),'advanced_options:calibration_iterations':3,
             'advanced_options:c7x_firmware_version':'11_00_00_00'})
    so=ort.SessionOptions()
    so.intra_op_num_threads=so.inter_op_num_threads=1
    s=ort.InferenceSession('transition.onnx',sess_options=so,providers=[ep,'CPUExecutionProvider'],
                           provider_options=[cfg,{}])
    s.disable_fallback()
    if s.get_providers()[0]!='TIDLExecutionProvider':
        raise RuntimeError('provider fallback')
    z=np.array([s.run(None,{'raw':v[None]})[0][0] for v in x])
    del s
    if not list(path.glob('*_net.bin')) or not np.isfinite(z).all():
        raise RuntimeError('no validated TI subgraph')
    if emulate:
        np.save('emulated%d.npy'%bits,z)
    print('finished',bits,emulate,len(z))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--bits',type=int,choices=(8,16))
    p.add_argument('--emulate',action='store_true')
    a=p.parse_args()
    if a.prepare:prepare(a.prepare,a.out)
    elif a.bits:build(a.bits,a.emulate)
    else:p.error('choose preparation or compilation')
