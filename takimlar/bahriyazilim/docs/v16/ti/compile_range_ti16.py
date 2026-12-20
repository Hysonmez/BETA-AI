"""TI x86 11.0 compiler, run on development inputs in a dedicated directory."""
import argparse
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort


def compile_stage(root, bits, stage, accuracy=1):
    root = Path(root).resolve()
    art = root / stage / ('tidl%d' % bits)
    art.mkdir(exist_ok=False)
    cal_path = root / stage / 'cal.npy'
    cal = np.load(cal_path if cal_path.exists() else root / 'cal.npy', allow_pickle=False)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    cfg = {'artifacts_folder': str(art), 'tidl_tools_path': os.environ['TIDL_TOOLS_PATH'],
           'debug_level': 0, 'min_subgraph_size': 1, 'tensor_bits': bits,
           'accuracy_level': accuracy, 'advanced_options:activation_clipping': 0,
           'advanced_options:weight_clipping': 0, 'advanced_options:calibration_frames': len(cal),
           'advanced_options:calibration_iterations': 3,
           'advanced_options:c7x_firmware_version': '11_00_00_00'}
    if accuracy == 9:
        cfg.update({'advanced_options:bias_calibration': 0})
    session = ort.InferenceSession(str(art.parent / 'model.onnx'), sess_options=opt,
                                   providers=['TIDLCompilationProvider', 'CPUExecutionProvider'],
                                   provider_options=[cfg, {}])
    session.disable_fallback()
    if session.get_providers()[0] != 'TIDLExecutionProvider':
        raise RuntimeError('TI compilation unavailable')
    for row in cal:
        session.run(None, {'x': row[None]})
    del session
    if not list(art.glob('*_net.bin')):
        raise RuntimeError('no offload')
    print('COMPILED', stage, bits, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage')
    ap.add_argument('bits', type=int, choices=(8, 16))
    ap.add_argument('--root', default='.')
    ap.add_argument('--accuracy', type=int, choices=[0, 1, 9], default=1)
    args = ap.parse_args()
    compile_stage(args.root, args.bits, args.stage, args.accuracy)
