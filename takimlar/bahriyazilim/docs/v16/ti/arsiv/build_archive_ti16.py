"""Create reference CPU graphs and 4-row history tiles. No refitting."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import onnx
import onnxruntime as ort

from training.bench14 import batch
from src.model14 import encode
from training.eval14 import datasets
from pack_ti16 import SIZES, pack, unpack


HERE=Path(__file__).resolve().parent


def graphs(path, b, tiled):
    m=onnx.load(path)
    del m.graph.value_info[:]
    for v in (m.graph.input[0],m.graph.output[0]):
        dims=v.type.tensor_type.shape.dim
        if tiled:
            dims[2].dim_value *= b
        else:
            dims[0].dim_value=b
    m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
    onnx.checker.check_model(m)
    return m.SerializeToString()


def session(path):
    s=ort.SessionOptions()
    s.intra_op_num_threads=s.inter_op_num_threads=1
    return ort.InferenceSession(str(path),s,providers=['CPUExecutionProvider'])


def forward(sess, a):
    return np.concatenate([sess.run(None,{'x':z})[0] for z in a])


def create(root, csvfile):
    root=Path(root)
    with Path(csvfile).open() as f:
        winner=next(csv.DictReader(f))
    folder=root/'accuracy'/winner['candidate']
    cal=np.load(folder/'cal.npy',allow_pickle=False)
    if hashlib.sha256((folder/'cal.npy').read_bytes()).hexdigest()!=winner['cal_sha256']:
        raise RuntimeError('calibration rows changed')
    if not (cal.shape==(96,16,4,16) and np.all(cal[:,:,:,0]==0) and np.all(cal[:,:,:,11:]==0)):
        raise ValueError('bad calibration shape')
    out=root/'archive'
    out.mkdir(exist_ok=False)
    original=Path('model/wave14.onnx')
    wide=folder/'model.onnx'
    ref=session(original)
    # No future rows or target values are used by model execution.
    z=encode(np.concatenate([g[:,:20] for _,_,g,_,_ in datasets('legacy')]))[0]
    x345=encode(batch())[0]
    assert len(z)==3286 and len(x345)==345
    np.save(out/'full.npy',np.concatenate([x345,z]))
    random=np.random.default_rng(1601)
    noisy=random.normal(size=(41,16,4,10)).astype('f')*8
    a=np.concatenate([x345[:36],noisy,cal[:,:,:,1:11]])
    y=forward(ref,a[:,None]).reshape(-1,30)
    checks=[]
    for b in SIZES:
        p=out/f'a{b}'
        p.mkdir()
        if b==1:
            shutil.copy(wide,p/'model.onnx')
            shutil.copy(original,p/'cpu.onnx')
        else:
            (p/'model.onnx').write_bytes(graphs(wide,b,True))
            (p/'cpu.onnx').write_bytes(graphs(original,b,False))
        calpack=pack(cal[:,:,:,1:11],b)
        assert len(calpack)*b==96
        np.save(p/'cal.npy',calpack)
        cpu=session(p/'cpu.onnx')
        data=np.pad(a,((0,-len(a)%b),(0,0),(0,0),(0,0)))
        cpu_out=forward(cpu,data.reshape(-1,b,16,4,10)).reshape(-1,30)[:len(a)]
        tile=session(p/'model.onnx')
        tiled=unpack(forward(tile,pack(a,b)[:,None]),len(a))
        np.testing.assert_allclose(y,cpu_out,atol=1e-4,rtol=1e-4)
        np.testing.assert_allclose(y,tiled,atol=1e-4,rtol=1e-4)
        # Permuting neighbors cannot affect a window's score.
        order=random.permutation(len(a))
        perm=unpack(forward(tile,pack(a[order],b)[:,None]),len(a))[np.argsort(order)]
        np.testing.assert_allclose(tiled,perm,atol=1e-6,rtol=1e-6)
        isolated=pack(a,b)
        isolated[-1].reshape(16,b,4,16)[:,len(a)%b or b:]=3
        masked=unpack(forward(tile,isolated[:,None]),len(a))
        np.testing.assert_array_equal(masked,tiled)
        checks.append(dict(size=b,examples=len(a),ref_cpu_max=float(abs(cpu_out-y).max()),
                           repack_max=float(abs(tiled-y).max()),permutation_max=float(abs(tiled-perm).max()),
                           tail_padding_max=float(abs(tiled-masked).max())))
        print(checks[-1])
    shutil.copytree(folder/'tidl16',out/'a1/tidl16',ignore=shutil.ignore_patterns('tempDir'))
    shutil.copy(HERE.parent/'compile_range_ti16.py',out/'compile_ti16.py')
    shutil.copy(HERE/'pack_ti16.py',out)
    for name in ('archive_ti16.py','archive_ti16.sh'):
        if (HERE/name).exists():
            shutil.copy(HERE/name,out/name)
    (out/'cpu_checks.json').write_text(json.dumps(checks,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--csvfile',default=HERE/'kalibrasyon.csv')
    create(**vars(ap.parse_args()))
