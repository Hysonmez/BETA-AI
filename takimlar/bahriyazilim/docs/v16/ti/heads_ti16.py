"""Numerically equivalent output rescaling. All 30 original values are restored after inference."""
import argparse
from pathlib import Path
import numpy as np


def prepare(src, dst):
    import onnx
    import onnxruntime as ort

    src,dst=Path(src),Path(dst)
    dst.mkdir(parents=True,exist_ok=False)
    for f in ('dev.npy','cal.npy'):
        (dst/f).write_bytes((src/f).read_bytes())
    base=src/'extra9/model.onnx'
    def run(path):
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        sess=ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])
        return np.stack([sess.run(None,{'x':row[None]})[0].ravel() for row in x])
    x=np.concatenate([np.load(dst/k,allow_pickle=False) for k in ('cal.npy','dev.npy')])
    y=run(base)
    for name,mult in (('loghalf',[1.,.5,1.]),('quarter',[.5,.25,.5])):
        rescale=np.repeat(mult,10).astype('f')
        d=dst/name
        d.mkdir()
        net=onnx.load(base)
        op=net.graph.node[-1]
        assert op.op_type=='Conv'
        for v in net.graph.initializer:
            if v.name in op.input[1:]:
                w=onnx.numpy_helper.to_array(v)
                assert w.shape[0]==30
                z=w*rescale.reshape([30]+[1]*(w.ndim-1))
                v.CopyFrom(onnx.numpy_helper.from_array(z,v.name))
        onnx.checker.check_model(net)
        onnx.save(net,d/'model.onnx')
        z=run(d/'model.onnx')/rescale
        np.testing.assert_allclose(z,y,atol=1e-5,rtol=1e-6)
        print(name,len(y),'max CPU difference',np.max(np.abs(y-z)))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    prepare(**vars(ap.parse_args()))
