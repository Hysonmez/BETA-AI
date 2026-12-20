"""Export standalone non-mutating prefix diagnostics from wave14. Host only."""
import argparse
import hashlib
from pathlib import Path

import numpy as np


def input_set(x):
    """Zero, one scalar impulse per coordinate, 10x7 scaled and 32 independent rows."""
    x = np.asarray(x)
    if x.shape != (128, 16, 4, 10) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError('unexpected development corpus')
    dev = x[np.linspace(0, len(x) - 1, 32, dtype=int)]
    scales = np.array([.125, .25, .5, 1., 2., 4., 8.], dtype=np.float32)
    scaled = (dev[:10, None] * scales[None, :, None, None, None]).reshape(-1, 16, 4, 10)
    pulse = np.eye(640, dtype='f').reshape(640, 16, 4, 10) * 8
    return np.concatenate([np.zeros_like(x[:1]), pulse, scaled, dev])


def prefix(model, stop, identity=True):
    """Cut after a ReLU for stages 1-4 or keep the full model for stage 5."""
    import copy
    import onnx
    if stop not in (2, 4, 6, 8, 9) or len(model.graph.node) != 9:
        raise ValueError('bad stage')
    if stop == 9:
        return copy.deepcopy(model)
    output = copy.deepcopy(onnx.shape_inference.infer_shapes(model, strict_mode=True))
    g = output.graph
    del g.node[stop:]
    dest = g.node[-1].output[0]
    used = {name for n in g.node for name in n.input}
    needed = [v for v in g.initializer if v.name in used]
    del g.initializer[:]
    g.initializer.extend(needed)
    info = next(v for v in g.value_info if v.name == dest)
    g.output[0].CopyFrom(info)
    if identity:
        # Preserve nonnegative intermediate activations even if the importer
        # would fuse away a trailing ReLU. This probe has its own quantization.
        c = info.type.tensor_type.shape.dim[1].dim_value
        weight = np.eye(c, dtype='f').reshape(c,c,1,1)
        g.initializer.extend([onnx.numpy_helper.from_array(weight, 'copy.weight'),
                              onnx.numpy_helper.from_array(np.zeros(c, dtype='f'), 'copy.bias')])
        g.node.extend([onnx.helper.make_node('Conv', [dest, 'copy.weight', 'copy.bias'],
                     ['raw'], name='CopyOutput', kernel_shape=[1, 1], strides=[1, 1],
                     pads=[0, 0, 0, 0], group=1, dilations=[1, 1])])
    else:
        g.node[-1].output[0] = 'raw'
    g.output[0].name = 'raw'
    del g.value_info[:]
    output = onnx.shape_inference.infer_shapes(output, strict_mode=True)
    onnx.checker.check_model(output)
    return output


def prepare(dst, cal_file, dev_file, model_file):
    import onnx
    dst = Path(dst)
    dst.mkdir(exist_ok=False, parents=True)
    m = onnx.load(model_file)
    cal = np.load(cal_file, allow_pickle=False)
    if cal.shape != (96, 16, 4, 10) or cal.dtype != np.float32 or not np.isfinite(cal).all():
        raise ValueError('bad calibration inputs')
    x = input_set(np.load(dev_file, allow_pickle=False))
    np.save(dst / 'dev.npy', x)
    np.save(dst / 'cal.npy', cal)
    for k, stop in enumerate((2, 4, 6, 8, 9), 1):
        stage = dst / ('s%d' % k)
        stage.mkdir()
        data = prefix(m, stop).SerializeToString() if stop < 9 else Path(model_file).read_bytes()
        print(k, len(data), hashlib.sha256(data).hexdigest())
        (stage / 'model.onnx').write_bytes(data)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('directory')
    ap.add_argument('--cal', default='run/cal14.npy')
    ap.add_argument('--dev', default='run/probe14.npy')
    ap.add_argument('--model', default='model/wave14.onnx')
    args = ap.parse_args()
    prepare(args.directory, args.cal, args.dev, args.model)
