"""Constant-width first 3 convolutions. Select only the unchanged 4x4 receptive field."""
from pathlib import Path
import argparse
import numpy as np


def prepare(src,cal,dst):
    import onnx
    import onnxruntime as ort

    src,cal,dst=Path(src),Path(cal),Path(dst)
    dst.mkdir(parents=True,exist_ok=False)
    calib=np.load(cal,allow_pickle=False)
    dev=np.load(src/'dev.npy',allow_pickle=False)
    np.save(dst/'dev.npy',dev)
    def run(path):
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        return ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])
    x=np.concatenate([calib,dev])
    ref=run('model/wave14.onnx')
    y=np.stack([ref.run(None,{'x':row[None]})[0].ravel() for row in x])
    for name,base,h,w,iy,ix in [('wide','pack2',4,16,0,1),
                                 ('tile','pack2',16,32,1,3),
                                 ('conv','stride4',16,32,1,3)]:
        d=dst/name
        d.mkdir()
        net=onnx.load(src/base/'model.onnx')
        g=net.graph
        del g.value_info[:]
        for n in g.node[:6]:
            if n.op_type=='Conv':
                next(a for a in n.attribute if a.name=='pads').ints[:]=[0,1,0,1]
        for v,hh,ww in ((g.input[0],h,w),(g.output[0],h//4,w//4)):
            dims=v.type.tensor_type.shape.dim
            dims[2].dim_value=hh
            dims[3].dim_value=ww
        net=onnx.shape_inference.infer_shapes(net,strict_mode=True)
        onnx.checker.check_model(net)
        onnx.save(net,d/'model.onnx')
        inputs=np.zeros((len(x),16,h,w),dtype='f')
        inputs[:,:,4*iy:4*iy+4,4*ix-3:4*ix+7]=x
        np.save(d/'cal.npy',inputs[:len(calib)])
        sess=run(d/'model.onnx')
        z=np.stack([sess.run(None,{'x':a[None]})[0][0,:,iy,ix] for a in inputs])
        np.testing.assert_allclose(z,y,atol=1e-4,rtol=1e-4)
        print(name,len(y),'max CPU difference',np.max(np.abs(y-z)))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('cal')
    ap.add_argument('dst')
    prepare(**vars(ap.parse_args()))
