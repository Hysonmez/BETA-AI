"""Build a single-row CPU ONNX graph from the frozen V1.9 arrays. No fitting."""
import hashlib
import json
import math
import numpy as np
import onnx
from onnx import helper as H, numpy_helper as NH, TensorProto as TP
from src.fusion19 import ROOT, WEIGHTS, load_weights

OUT=ROOT/'model/v110/margin'


def graph():
    weights=load_weights()
    nodes=[]
    arrays={}
    cache={}
    def value(a):
        if isinstance(a,str):
            return a
        a=np.asarray(a,dtype='d')
        key=a.shape,a.tobytes()
        if key not in cache:
            name=f'c{len(arrays)}'
            cache[key]=name
            arrays[name]=NH.from_array(a,name)
        return cache[key]
    def index(i):
        name=f'i{len(arrays)}'
        arrays[name]=NH.from_array(np.array(i,dtype='int64'),name)
        return name
    def op(kind,*args,**kwargs):
        out=f'x{len(nodes)}'
        nodes.append(H.make_node(kind,[value(v) for v in args],[out],name=out,**kwargs))
        return out
    def get(x,i):return op('Gather',x,index(i),axis=0)
    def add(a,b):return op('Add',a,b)
    def sub(a,b):return op('Sub',a,b)
    def mul(a,b):return op('Mul',a,b)
    def div(a,b):return op('Div',a,b)
    def sqrt(x):return op('Sqrt',x)
    def log1p(x):return op('Log',add(1.,x))
    def norm(x):return sqrt(op('ReduceSum',mul(x,x),index([-1]),keepdims=0))
    def mean(x):return op('ReduceMean',x,axes=[0],keepdims=0)
    def dot(a,b):return op('ReduceSum',mul(a,b),keepdims=0)
    def cat(*args):return op('Concat',*args,axis=0)
    def dense(x,name):
        def param(k):return weights[name+'_'+k]
        t=op('Clip',div(sub(x,param('mean')),param('std')),-5.,5.)
        def layer(a,i):return add(op('MatMul',a,param('w'+i)),param('b'+i))
        return layer(op('Tanh',layer(t,'1')),'2')
    def acos(x):
        # ORT's Acos kernel only accepts float. Use two half-angle reductions
        # and the analytic asin series on [0,sin(pi/8)] in double precision.
        a=mul(.5,sub(1.,op('Abs',x)))
        u=div(a,mul(2.,add(1.,sqrt(sub(1.,a)))))
        c=[4.*math.comb(2*k,k)/(4**k*(2*k+1)) for k in range(17)]
        terms=op('Pow',u,np.arange(len(c),dtype='d'))
        angle=mul(sqrt(u),dot(terms,c))
        return op('Where',op('Less',x,0.),sub(math.pi,angle),angle)
    g=op('Reshape','g',index([20,3]))
    z=op('Reshape','z',index([62]))
    c=mean(g)
    v=sub(g,c)
    r=.97
    u=get(v,list(range(1,19)))
    y=add(get(v,list(range(2,20))),mul(r*r,get(v,list(range(18)))))
    coeff=op('Clip',div(dot(y,u),add(.005,dot(u,u))),-2*r,2*r)
    omega=acos(div(coeff,2*r))
    noise=mean(norm(sub(y,mul(coeff,u))))
    last=get(v,19)
    p=sub(mul(coeff,last),mul(r*r,get(v,18)))
    q=sub(mul(coeff,p),mul(r*r,last))
    change=norm(sub(q,p))
    mid=norm(add(q,c))
    physical=sqrt(add(mul(mid,mid),div(mul(change,change),12.)))
    scale=sqrt(add(.04,div(dot(g,g),20.)))
    speed=norm(g)
    d=sub(get(g,list(range(1,20))),get(g,list(range(19))))
    delta=norm(d)
    accel=norm(sub(get(d,list(range(1,19))),get(d,list(range(18)))))
    lastg=get(g,19)
    lastd=get(d,18)
    mu=get(z,[0,31])
    tail=op('Max',add(.025,mul(.05,mu)),sub(get(z,[21,52]),mu))
    a,b=get(mu,0),get(mu,1)
    predictions=cat(mu,op('Reshape',physical,index([1])))
    def pack(*items):
        return cat(*(op('Reshape',i,index([1])) for i in items))
    # Gather feature groups before normalization to avoid repeated divisions.
    linear=pack(noise,change,mid,norm(c),get(speed,19),mean(get(speed,[17,18,19])),
                mean(delta),get(delta,18),mean(accel),get(accel,17),
                norm(add(lastg,mul(2.,lastd))),
                div(dot(lastd,lastg),scale),op('Abs',sub(a,b)),op('Abs',sub(a,physical)))
    logs=log1p(cat(predictions,tail))
    scaled=div(cat(linear,predictions,tail,get(z,[1,2,32,33])),scale)
    features=cat(pack(op('Log',scale),omega),get(scaled,list(range(14))),get(logs,[2]),
                 get(scaled,[16]))
    for i in (0,1):
        features=cat(features,get(logs,[i]),get(scaled,[14+i,17+i]),get(logs,[3+i]),
                     get(z,[20+31*i]),get(scaled,[19+2*i,20+2*i]))
    x=op('Clip',features,-12.,12.)
    w=op('Softmax',dense(x,'gate'),axis=0)
    m=dot(w,predictions)
    spread=sub(op('ReduceMax',predictions,keepdims=0),op('ReduceMin',predictions,keepdims=0))
    a=dense(cat(x,pack(log1p(m),log1p(spread),div(sub(m,1.5),add(.2,m)))),'risk')
    risk=op('Sigmoid',op('Clip',get(a,[0]),-25.,25.))
    # log(1+exp(x)) on the bounded output of the frozen tanh network.
    learned=mul(log1p(op('Exp',get(a,[1]))),add(.25,m))
    reserve=op('Max',add(.025,mul(.05,m)),add(mul(.55,get(tail,[0])),mul(.72,learned)))
    cat(op('Reshape',m,index([1])),risk,reserve,w,learned,get(tail,[0]),get(predictions,[2]))
    nodes[-1].output[0]='forecast'
    def tensor(n,shape):return H.make_tensor_value_info(n,TP.DOUBLE,shape)
    model=H.make_model(H.make_graph(nodes,'fusion110',[tensor('g',[1,20,3]),tensor('z',[1,2,31])],
                                    [tensor('forecast',[9])],list(arrays.values())),
                       opset_imports=[H.make_opsetid('',13)],ir_version=7)
    onnx.checker.check_model(model,full_check=True)
    return model


def save():
    model=graph()
    blob=model.SerializeToString()
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'margin.onnx').write_bytes(blob)
    info=dict(sha256=hashlib.sha256(blob).hexdigest(),
              source_sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
              opset=13,ir=7,dtype='double',nodes=len(model.graph.node))
    (OUT/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)


if __name__=='__main__':
    save()
