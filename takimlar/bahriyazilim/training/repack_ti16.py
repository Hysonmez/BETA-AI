"""CPU-equivalent alternatives for the 4x4 full-map convolution in wave14."""
from pathlib import Path
import argparse
import numpy as np


def stride4(m):
    """For exactly 4x4 inputs a valid 4x4 filter's stride never changes its only output."""
    import copy
    import onnx
    m = copy.deepcopy(m)
    c = m.graph.node[6]
    if c.op_type != 'Conv' or list(next(a for a in c.attribute if a.name=='kernel_shape').ints) != [4, 4]:
        raise ValueError('wave14 head expected')
    next(a for a in c.attribute if a.name=='strides').ints[:] = [4, 4]
    del m.graph.value_info[:]
    m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
    onnx.checker.check_model(m)
    return m


def pack2(m):
    """Move four quadrants within a 2x2 cell to channels. No activation in between."""
    import copy
    import onnx
    m = copy.deepcopy(m)
    g = m.graph
    c = g.node[6]
    if c.op_type != 'Conv':
        raise ValueError('wave14 head expected')
    weight = next(v for v in g.initializer if v.name == c.input[1])
    w = onnx.numpy_helper.to_array(weight)
    if w.shape != (48,32,4,4):
        raise ValueError('wave14 weight shape expected')
    # For every k=(dy,dx), channel c, select z[2i+dy,2j+dx] exactly once.
    rearrange = np.eye(32*4, dtype='f').reshape(128,32,2,2)
    g.initializer.extend([onnx.numpy_helper.from_array(rearrange, 'pack.weight'),
                          onnx.numpy_helper.from_array(np.zeros(128,dtype='f'), 'pack.bias')])
    pack = onnx.helper.make_node('Conv', [c.input[0], 'pack.weight', 'pack.bias'],
                ['packed'], name='SpaceToChannels', kernel_shape=[2,2], strides=[2,2],
                pads=[0,0,0,0], group=1, dilations=[1,1])
    effective = w.reshape(48,32,2,2,2,2).transpose(0,1,3,5,2,4).reshape(48,128,2,2)
    weight.CopyFrom(onnx.numpy_helper.from_array(effective,weight.name))
    c.input[0] = 'packed'
    for a in c.attribute:
        if a.name in ('kernel_shape','strides'):
            a.ints[:] = [2,2]
    g.node.insert(6, pack)
    del g.value_info[:]
    m = onnx.shape_inference.infer_shapes(m,strict_mode=True)
    onnx.checker.check_model(m)
    return m


def prepare(src, out):
    import onnx
    import onnxruntime as ort
    src, out = Path(src), Path(out)
    out.mkdir(parents=True,exist_ok=False)
    ref = src / 's5/model.onnx'
    model = onnx.load(ref)
    def evaluate(f):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        session = ort.InferenceSession(str(f),sess_options=opts,providers=['CPUExecutionProvider'])
        return np.stack([session.run(None,{'x':a[None]})[0].ravel() for a in data])
    for name in ('cal.npy', 'dev.npy'):
        (out / name).write_bytes((src / name).read_bytes())
    data = np.concatenate([np.load(src / f,allow_pickle=False) for f in ('cal.npy', 'dev.npy')])
    y = evaluate(ref)
    for name, transform in (('stride4',stride4), ('pack2',pack2)):
        stage = out / name
        stage.mkdir()
        net = stage / 'model.onnx'
        onnx.save(transform(model),net)
        z = evaluate(net)
        np.testing.assert_allclose(z,y,atol=1.e-4,rtol=1.e-4)
        print(name,len(y),'max CPU difference',np.abs(y-z).max())


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('out')
    prepare(**vars(ap.parse_args()))
