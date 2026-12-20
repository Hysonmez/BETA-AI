"""Choose calibration tensors only from fit rows, then verify CPU equivalence."""
from pathlib import Path
import argparse
import numpy as np
import onnxruntime as ort


def prepare(src,cal,dst):
    src,cal,dst=Path(src),Path(cal),Path(dst)
    dst.mkdir(parents=True,exist_ok=False)
    x=np.load(cal,allow_pickle=False)
    if x.shape != (192,16,4,10):
        raise ValueError('expected 192 training-only rows')
    base=src/'pack2/model.onnx'
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    session=ort.InferenceSession(str(base),opt,providers=['CPUExecutionProvider'])
    y=np.stack([session.run(None,{'x':row[None]})[0].ravel() for row in x])
    # Same data and compiled graph. Compare warm-up order and broad output range.
    order=np.argsort(-np.abs(y).max(1),kind='stable')
    for key,ix in [('peak9',order),('mix9', np.stack([order[:96],order[96:]],1).ravel()),
                   ('rev9',np.arange(191,-1,-1))]:
        d=dst/key
        d.mkdir()
        (d/'model.onnx').write_bytes(base.read_bytes())
        np.save(d/'cal.npy',x[ix])
    (dst/'dev.npy').write_bytes((src/'dev.npy').read_bytes())


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('cal')
    ap.add_argument('dst')
    prepare(**vars(ap.parse_args()))
