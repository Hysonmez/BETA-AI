"""Package the four existing ONNX models into a single static opset 13 graph.

No optimization of parameters or thresholds. All four dense stacks are
retained, including their unused training heads. The extra input column in
the two ratio models and the extra output row are exactly zero.
"""
import argparse
import hashlib
import json
import platform
import time

import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as NH
import onnxruntime as ort

from src import hf19, fasthf19 as fast


def sha(b):
    return hashlib.sha256(b).hexdigest()


def original():
    policy=json.loads(fast.POLICY.read_text())
    nets=[]
    for seed in (1901,1902,1903,1904):
        raw=(hf19.MODEL/f'{seed}.onnx').read_bytes()
        if sha(raw)!=policy['sha256'][str(seed)]:
            raise ValueError('source weight integrity')
        graph=onnx.load_from_string(raw).graph
        arrays={t.name:NH.to_array(t) for t in graph.initializer}
        layers=[(arrays[n.input[1]],arrays[n.input[2]]) for n in graph.node if n.op_type=='Gemm']
        if len(layers)!=4 or len(arrays)!=8:
            raise ValueError('unexpected dense stack')
        if seed>=1903:
            w,b=layers[0]
            layers[0]=(np.pad(w,((0,0),(0,1))),b)
            w,b=layers[-1]
            layers[-1]=(np.pad(w,((0,1),(0,0))),np.pad(b,(0,1)))
        nets.append(layers)
    return nets


def build():
    params=original()
    nodes=[]
    const=[]
    def op(name,*args,**attrs):
        output='v'+str(len(nodes))
        nodes.append(H.make_node(name,list(args),[output],name=output,**attrs))
        return output
    def c(data,dtype=np.float32):
        name='k'+str(len(const))
        const.append(NH.from_array(np.array(data,dtype=dtype),name=name))
        return name
    def idx(a):
        return c(a,np.int64)
    def reshape(a,*shape):
        return op('Reshape',a,idx(shape))
    def mean(a,i):
        return op('ReduceMean',a,axes=[i],keepdims=0)
    def power(a,i):
        return op('ReduceSum',op('Mul',a,a),idx([i]),keepdims=0)
    def silu(a):
        return op('Mul',a,op('Sigmoid',a))
    def take(a,i,axis=0):
        return op('Gather',a,idx(i),axis=axis)
    def clip(a,lo,hi):
        return op('Clip',a,c(lo),c(hi))
    # Shared causal feature map, as in src.hf19.encode.
    s=op('Sqrt',op('Add',mean(power('raw',2),1),c(.04)))
    a=reshape(op('Div','raw',s),16,5,3)
    m=mean(a,1)
    d=op('Sub',mean(take(a,[3,4],1),1),mean(take(a,[0,1],1),1))
    line=op('Mul',reshape(op('Div',d,c(3)),16,1,3),c(np.arange(-2,3).reshape(1,5,1)))
    residual=op('Sub',op('Sub',a,reshape(m,16,1,3)),line)
    noise=op('Sqrt',mean(power(residual,2),1))
    fir=op('MatMul',c(np.pad(hf19.FIR,((0,0),(4,0)))),m)
    vectors=op('Concat',m,op('Mul',d,c(2)),fir,axis=0)
    mag=op('Sqrt',power(vectors,1))
    log_s=op('Log',s)
    x=reshape(clip(op('Concat',reshape(vectors,105),mag,op('Mul',noise,c(4)),log_s,axis=0),-10,10),1,157)
    # Four independent affine stacks. First matrix is a single concatenation,
    # remaining layers are batched 1xN matrix products, no cross-model mixing.
    first=np.concatenate([net[0][0] for net in params])
    bias=np.concatenate([net[0][1] for net in params])
    h=reshape(silu(op('Gemm',x,c(first),c(bias),transB=1)),4,1,128)
    for layer in (1,2,3):
        weights=np.stack([net[layer][0].T for net in params])
        bias=np.stack([net[layer][1] for net in params])[:,None,:]
        h=op('Add',op('MatMul',h,c(weights)),c(bias))
        if layer<3:
            h=silu(h)
    h=reshape(h,4,15)
    normal=take(h,[0,1])
    loc=take(normal,[0],1)
    mu=op('Softplus',loc)
    q=op('Add',mu,op('Softplus',take(normal,[1],1)))
    direct=op('Concat',mu,q,axis=1)
    ratio=take(h,[2,3])
    center=take(ratio,[0],1)
    width=op('Add',c(.025),op('Softplus',op('Sub',take(ratio,[1],1),c(2))))
    quantile=op('Add',center,op('Mul',c(2.19722457733622),width))
    second=op('Softplus',op('Concat',center,quantile,axis=1))
    lp=op('Div',op('Sub',op('Sub',c(.4054651081081644),log_s),center),width)
    scores=clip(op('Concat',direct,second,axis=0),0,8)
    logits=clip(op('Concat',take(normal,[2],1),lp,axis=0),-25,25)
    # Retain float64 ensemble averaging after the four float32 networks.
    one=c(1,np.float64)
    vel=op('Mul',op('Cast',s,to=T.DOUBLE),op('Sub',op('Exp',op('Cast',scores,to=T.DOUBLE)),one))
    prob=op('Div',one,op('Add',one,op('Exp',op('Neg',op('Cast',logits,to=T.DOUBLE)))))
    nodes.append(H.make_node('ReduceMean',[op('Concat',vel,prob,axis=1)],['scores'],axes=[0],keepdims=1))
    graph=H.make_graph(nodes,'STABIL_HF19',[H.make_tensor_value_info('raw',T.FLOAT,[1,80,3])],
                        [H.make_tensor_value_info('scores',T.DOUBLE,[1,3])],const)
    model=H.make_model(graph,opset_imports=[H.make_opsetid('',13)],ir_version=7,producer_name='STABIL')
    onnx.checker.check_model(model,full_check=True)
    return model.SerializeToString()


def validate(raw):
    """Check recorded and generated histories, including every used decision boundary."""
    from training.confirm17 import load, DATA
    fused=fast.session(raw)
    original=hf19.Predictor()
    cutoff=original.cutoff
    records={}

    def compare(name,h):
        scores=np.asarray([fused.run(None,{'raw':r[None]})[0][0] for r in h])
        ref=np.asarray([[z['mu'],z['upper'],z['prob']] for z in map(original.infer,h)])
        if not (np.isfinite(scores).all() and np.isfinite(ref).all()):
            raise ValueError('nonfinite score')
        np.testing.assert_allclose(scores,ref,rtol=2.e-5,atol=5.e-6)
        def bits(a):
            mu,up,p=a.T
            return np.column_stack([mu<=1.5,up<=1.5,p>=cutoff,p>=.9,
                                    (mu<=1.5)&(p>=cutoff),(up<=1.5)&(p>=.9)])
        changes=(bits(scores)!=bits(ref)).sum(0)
        if changes.any():
            raise ValueError((name,changes.tolist()))
        diff=np.max(abs(scores-ref),axis=0)
        records[name]=dict(windows=len(h),max_abs=diff.tolist(),changed=changes.tolist())

    for rec in json.loads((DATA/'manifest.json').read_text()):
        x=load(rec)[0]
        h=np.stack([x[:,j:j+80,:3] for j in range(0,90,10)],1)
        compare(rec['key'],h.reshape(-1,80,3))
    rng=np.random.default_rng(1919)
    synthetic=rng.normal(size=(255,80,3))*np.geomspace(.02,200,255)[:,None,None]
    synthetic=np.concatenate([synthetic,np.zeros((1,80,3))]).astype('f')
    compare('synthetic',synthetic)

    # Interleave the original and fused calls so that both see the same load.
    # Only the frozen graph has been built; its report is generated below.
    fused_api=fast.Predictor.__new__(fast.Predictor)
    fused_api.engine=fused
    fused_api.cutoff=cutoff
    sample=h.reshape(-1,80,3)
    clocks=[[],[]]
    for i in range(2050):
        x=sample[i%len(sample)]
        for j in (i%2,1-i%2):
            impl=(original,fused_api)[j]
            started=time.perf_counter_ns()
            impl.infer(x)
            end=time.perf_counter_ns()
            if i>=50:
                clocks[j].append((end-started)/1.e3)
    latency={k:dict(zip(['median','p95','p99'],np.percentile(c,[50,95,99])))
             for k,c in zip(('original','fused'),clocks)}
    policy=fast.POLICY.read_bytes()
    return dict(sha256=sha(raw),bytes=len(raw),policy_sha256=sha(policy),
            original=json.loads(policy),ir=7,opset=13,
            engine='CPUExecutionProvider',machine=platform.machine(),os=platform.system(),
            python=platform.python_version(),numpy=np.__version__,ort=ort.__version__,
            onnx=onnx.__version__,columns=['mu','upper','prob'],
            decisions=['mu<=1.5','upper<=1.5','p>=.98','p>=.90','offer','strict'],
            recorded=sum(r['windows'] for k,r in records.items() if k!='synthetic'),
            synthetic=len(synthetic),groups=records,
            max_abs=np.max([r['max_abs'] for r in records.values()],axis=0).tolist(),
            recorded_max_abs=np.max([r['max_abs'] for k,r in records.items() if k!='synthetic'],axis=0).tolist(),
            changed=np.sum([r['changed'] for r in records.values()],axis=0).tolist(),
            calls_each=2000,latency_us=latency)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    payload=build()
    report=validate(payload)
    if args.verify_only:
        if fast.WEIGHTS.read_bytes()!=payload:
            raise ValueError('different bundle')
    else:
        fast.WEIGHTS.parent.mkdir(exist_ok=True,parents=True)
        fast.REPORT.parent.mkdir(exist_ok=True,parents=True)
        fast.WEIGHTS.write_bytes(payload)
        fast.REPORT.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['recorded'],report['recorded_max_abs'],report['changed'],report['latency_us'])
