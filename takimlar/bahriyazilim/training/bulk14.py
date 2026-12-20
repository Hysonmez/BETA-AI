"""Offline, independent Doppler packet scoring. No waiting for a batch at sea."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import onnxruntime as ort
from src.quality11 import ROOT,features,transform,pack
from .score11 import read

SIZE=16
def inputs(ids):
    with np.load(ROOT/'model/quality11.npz',allow_pickle=False) as w:
        scale=w['scale']
    return [(transform(features(v,g),scale),err) for i in ids for _,_,v,g,err,_ in read(i)]

def tiles(ds):
    samples=np.concatenate([a for a,y in ds])
    n=len(samples)
    cells=SIZE**2
    buf=np.zeros(((n+cells-1)//cells*cells,48),dtype=np.float32)
    buf[:n]=samples*16
    return np.ascontiguousarray(buf.reshape(-1,SIZE,SIZE,48).transpose(0,3,1,2))

def convert():
    import onnx
    m=onnx.load(ROOT/'model/quality11.onnx')
    for layer in m.graph.node:
        if layer.op_type=='Conv':
            assert list(next(a for a in layer.attribute if a.name=='kernel_shape').ints)==[1,1]
        elif layer.op_type!='Relu':
            raise ValueError('pointwise graph required')
    del m.graph.value_info[:]
    for value in (m.graph.input[0],m.graph.output[0]):
        for k in (2,3):
            value.type.tensor_type.shape.dim[k].dim_value=SIZE
    m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
    onnx.checker.check_model(m)
    onnx.save(m,ROOT/'model/bulk14.onnx')
    for kind,keys in [('cal',range(6,10)),('probe',(10,11))]:
        data=inputs(keys)
        x=tiles(data)
        np.save(ROOT/'run'/(kind+'bulk14.npy'),x)
        print(kind,len(data),sum(len(z) for z,y in data),x.shape)

def session(engine,original=False):
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    providers=['CPUExecutionProvider']
    options=[{}]
    model='quality11' if original else 'bulk14'
    if engine!='cpu':
        ep='TIDLExecutionProvider'
        providers.insert(0,ep)
        options.insert(0,dict(artifacts_folder=str(ROOT/'model'/('bulk14-'+engine)),debug_level=0))
    a=ort.InferenceSession(str(ROOT/'model'/(model+'.onnx')),sess_options=opt,providers=providers,provider_options=options)
    a.disable_fallback()
    if a.get_providers()[0]!=providers[0]:
        raise RuntimeError('fallback')
    return a

def scores(net,x):
    return np.concatenate([net.run(None,{'x':a[None]})[0][0,0].ravel() for a in x])

def run(engine):
    net=session(engine)
    normal=session('cpu',True)
    data=inputs((12,13))
    lengths=[len(v) for v,_ in data]
    x=tiles(data)
    n=sum(lengths)
    ref=np.concatenate([normal.run(None,{'x':pack(a)})[0][0,0].ravel()[:len(a)] for a,y in data])
    score=scores(net,x)[:n]
    # Only valid, real cells can be picked, including windows across tile boundaries.
    def indices(raw):
        return [int(u.argmin()) for u in np.split(raw,np.cumsum(lengths)[:-1])]
    base=indices(ref)
    pick=indices(score)
    err=[float(d[1][j]) for d,j in zip(data,pick)]
    if min(err)<0:
        raise ValueError('missing reference')
    times=[]
    for i in range(24):
        start=time.perf_counter_ns()
        z=scores(net,x)[:n]
        stop=time.perf_counter_ns()
        if not np.array_equal(score,z):
            raise ValueError('unstable output')
        if i>=4:
            times.append((stop-start)/1.e6)
    return dict(engine=engine,windows=len(data),packets=n,tiles=len(x),masked=len(x)*SIZE**2-n,
                input=hashlib.sha256(x.tobytes()).hexdigest(),mae=float(abs(ref-score).mean()),
                maximum=float(abs(ref-score).max()),different=sum(a!=b for a,b in zip(pick,base)),
                selected_error=float(np.mean(err)),p50=float(np.median(times)),p95=float(np.percentile(times,95)),
                ms=times,choices=pick,values=score.tolist())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--convert',action='store_true')
    p.add_argument('--engine',choices=('cpu','tidl8','tidl16'))
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.convert:
        convert()
    if a.engine:
        r=run(a.engine)
        a.out.write_text(json.dumps(r,allow_nan=False)+'\n')
        print({k:v for k,v in r.items() if not isinstance(v,list)},flush=True)
