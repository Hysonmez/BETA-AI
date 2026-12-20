"""Portable wave14 prefix probe. Only requires NumPy and the existing ONNX Runtime."""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np


def checksum(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def validate_inputs(x):
    if x.shape != (743, 16, 4, 10) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError('invalid probe tensor')
    if np.any(x[0]) or not np.array_equal(x[1:641].reshape(640, 640), 8*np.eye(640, dtype='f')):
        raise ValueError('bad reference or impulse')
    scales = np.array([.125, .25, .5, 1., 2., 4., 8.], dtype=np.float32)
    if not np.array_equal(x[641:711].reshape(10, 7, -1),
                          x[-32:-22].reshape(10, 1, -1)*scales[None, :, None]):
        raise ValueError('bad scales')


def summarize_y(y):
    if y.ndim != 2 or y.shape[0] != 743 or not np.isfinite(y).all():
        raise ValueError('invalid response')
    changed = np.any(y[1:641] != y[0], axis=1).reshape(16, 4, 10)
    return dict(distinct_dev=int(len(np.unique(y[-32:], axis=0))),
                pulse_responses=int(changed.sum()),
                pulse_per_channel=changed.sum((1, 2)).tolist(),
                scales_distinct=[int(len(np.unique(r, axis=0))) for r in y[641:711].reshape(10, 7, -1)])


def run(root, stage, engine, out, host=False):
    import onnxruntime as ort
    root, out = Path(root).resolve(), Path(out).resolve()
    out.mkdir(exist_ok=True, parents=True)
    folder = root / stage
    model = folder / 'model.onnx'
    x = np.load(root / 'dev.npy', allow_pickle=False)
    validate_inputs(x)
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    providers = ['CPUExecutionProvider']
    options = [{}]
    meta = {'stage': stage, 'engine': engine, 'machine': platform.machine(),
            'runtime': ort.__version__, 'numpy': np.__version__,
            'model_sha256': checksum(model), 'input_sha256': checksum(root / 'dev.npy')}
    if engine != 'cpu':
        art = folder / engine
        files = sorted(art.glob('*.bin'))
        if len(files) != 2:
            raise ValueError('expected one compiled partition')
        meta['artifacts'] = {f.name: checksum(f) for f in files}
        providers.insert(0, 'TIDLExecutionProvider')
        opt = {'artifacts_folder': str(art), 'debug_level': 0}
        if host:
            opt.update(tidl_tools_path=os.environ['TIDL_TOOLS_PATH'])
        options.insert(0, opt)
    if providers[0] not in ort.get_available_providers():
        raise RuntimeError('required provider missing')
    session = ort.InferenceSession(str(model), sess_options=cfg, providers=providers,
                                   provider_options=options)
    session.disable_fallback()
    if session.get_providers()[0] != providers[0]:
        raise RuntimeError('unintended fallback')
    meta['providers'] = session.get_providers()
    dims = tuple(session.get_inputs()[0].shape)
    h,w,iy,ix = (4,16,0,1) if stage=='wide' else (16,32,1,3)
    if dims != (1,16,h,w):
        raise ValueError('unexpected input shape')

    def once(v):
        u = np.zeros((1,16,h,w), dtype='f')
        u[0,:,4*iy:4*iy+4,4*ix-3:4*ix+7] = v
        a = session.run(None, {'x': u})[0]
        return a[0,:,iy,ix].copy()

    # Repeat the real rows in reverse order upon completion.
    once(x[-1])
    t0 = time.perf_counter()
    y = np.stack([once(v) for v in x])
    meta['elapsed_s'] = time.perf_counter()-t0
    repeat = np.stack([once(v) for v in x[-32:][::-1]])[::-1]
    meta['repeat_max'] = float(np.max(np.abs(y[-32:] - repeat)))
    meta.update(summarize_y(y))
    # Intermediate raw arrays only for the 32 real rows and scales, plus
    # signed maxima over channels for inspection of individual impulses.
    prefix = out / (stage+'-'+engine)
    diff = y[1:641]-y[0]
    np.savez_compressed(str(prefix)+'.npz', dev=y[-32:], scales=y[641:711],
                        reference=y[:1], pulse_max=np.max(np.abs(diff), axis=1),
                        pulse_arg=np.argmax(np.abs(diff), axis=1))
    (out / (prefix.name+'.json')).write_text(json.dumps(meta, indent=2)+'\n')
    print('PROBE_OK', json.dumps(meta, separators=(',', ':')), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage')
    parser.add_argument('engine', choices=['cpu', 'tidl16', 'tidl8'])
    parser.add_argument('out')
    parser.add_argument('--root', default='.')
    parser.add_argument('--host', action='store_true')
    run(**vars(parser.parse_args()))
