"""One-history wave14 engineering check over archived 345 motion inputs, no labels."""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort

from probe16 import checksum


def test(engine, folder, out, host):
    out = Path(out)
    out.mkdir(exist_ok=True,parents=True)
    folder = Path(folder).resolve()
    model = folder / 'model.onnx'
    x = np.load('dev345.npy',allow_pickle=False)
    if x.shape != (345,16,4,10) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError('unexpected tensors')
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    providers = ['CPUExecutionProvider']
    options = [{}]
    info = {'stage': folder.name, 'engine': engine, 'runtime': ort.__version__,
            'model_sha256': checksum(model), 'input_sha256': checksum('dev345.npy')}
    if engine!='cpu':
        art = folder/engine
        info['artifacts']={p.name:checksum(p) for p in sorted(art.glob('*.bin'))}
        if len(info['artifacts'])!=2:
            raise ValueError('expected one subgraph')
        providers.insert(0,'TIDLExecutionProvider')
        opts=dict(artifacts_folder=str(art),debug_level=0)
        if host:
            opts.update(tidl_tools_path=os.environ['TIDL_TOOLS_PATH'])
        options.insert(0,opts)
    if providers[0] not in ort.get_available_providers():
        raise RuntimeError('provider unavailable')
    session=ort.InferenceSession(str(model),sess_options=cfg,providers=providers,provider_options=options)
    session.disable_fallback()
    if session.get_providers()[0]!=providers[0]:
        raise RuntimeError('unintended fallback')

    h,w,iy,ix=(4,16,0,1) if folder.name=='wide' else (16,32,1,3)
    def once(row):
        v=np.zeros((1,16,h,w),dtype='f')
        v[0,:,iy*4:iy*4+4,ix*4-3:ix*4+7]=row
        return session.run(None,{'x':v})[0][0,:,iy,ix].copy()

    for row in x[:32]:
        once(row)
    elapsed=[]
    raw=[]
    for row in x:
        start=time.perf_counter_ns()
        raw.append(once(row))
        elapsed.append(time.perf_counter_ns()-start)
    y=np.stack(raw)
    if not np.isfinite(y).all():
        raise ValueError('nonfinite output')
    # A repeat in the reverse order checks hidden cross-input state.
    repeat=np.stack([once(row) for row in x[::-1]])[::-1]
    duration=np.array(elapsed)*1e-6
    info.update(distinct=len(np.unique(y,axis=0)),repeat_max=float(np.abs(y-repeat).max()),
                median_ms=float(np.median(duration)),p95_ms=float(np.percentile(duration,95)))
    np.savez_compressed(out/(engine+'.npz'),raw=y,times_ms=duration)
    (out/(engine+'.json')).write_text(json.dumps(info,indent=2)+'\n')
    print('VALIDATED',json.dumps(info,separators=(',',':')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('engine',choices=['cpu','tidl8','tidl16'])
    p.add_argument('folder')
    p.add_argument('out')
    p.add_argument('--host',action='store_true')
    test(**vars(p.parse_args()))
