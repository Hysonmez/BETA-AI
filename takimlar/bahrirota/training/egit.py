"""Reproducible synthetic training scenes. No field data or physical accuracy claims."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from aqua import H, W, ROWS, ROOT, features


def image(rng, y, kind):
    v = rng.uniform(145,245)
    bg = v+rng.uniform(-8,8,3)
    x = np.linspace(-1,1,W)[None,:,None]
    z = np.arange(H)[:,None]
    a = (bg+rng.uniform(-16,16)*x+ (z[:,:,None]/H)*rng.uniform(-20,20))
    a += rng.normal(0, rng.uniform(1,6), a.shape)
    if kind != 'empty':
        surface = y + rng.uniform(0,2.4)*np.sin(rng.uniform(3,10)*x[0,:,0])
        if kind == 'blue':
            loss = np.array([1,.45,.14])*rng.uniform(35,150)
        else:
            loss = rng.uniform(9,38)*rng.uniform(.7,1.2,3)
        a -= (z>=surface)[...,None]*loss
        a -= (np.abs(z-surface)<.8)[...,None]*rng.uniform(0,55)
    for _ in range(rng.integers(0,4)):
        i = rng.integers(W)
        a[:,i:i+rng.integers(2,16),:] += rng.uniform(-40,60)
    if rng.random() < .6:
        i = rng.integers(10,H-10)
        a[i:i+2] -= rng.uniform(8,45)
    return a.clip(0,255).astype('uint8')


def train():
    import onnx
    from onnx import helper as oh, numpy_helper as nh, TensorProto as TT
    rng = np.random.default_rng(423)
    data, labels = [], []
    for k in range(400):
        y = rng.integers(16, H-16)
        kind = ('blue','clear','empty','blue','clear')[k%5]
        f = features(image(rng,y,kind))
        d = abs(ROWS-y)
        valid = d>6 if kind!='empty' else np.ones(len(d),bool)
        if kind!='empty':
            data.append(f[d<=1])
            labels.extend([1]*3)
        hard = np.flatnonzero(valid)
        idx = np.r_[rng.choice(hard,9,replace=False),hard[np.argsort(f[hard,0])[-5:]]]
        data.append(f[idx])
        labels.extend([0]*len(idx))
    x = np.concatenate(data).astype(float)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    x = np.c_[(x-mu)/sd,np.ones(len(x))]
    w = np.zeros(x.shape[1])
    for _ in range(25):
        p = 1/(1+np.exp(-(x@w).clip(-40,40)))
        h = (x.T*(p*(1-p)))@x+np.eye(len(w))*2
        w -= np.linalg.solve(h, x.T@(p-labels)+2*w)
    a = w[:-1]/sd
    b = w[-1]-a@mu
    graph = oh.make_graph([
        oh.make_node('Gemm',['x','w','b'],['z']),
        oh.make_node('Sigmoid',['z'],['score'])], 'su_cizgisi',
        [oh.make_tensor_value_info('x',TT.FLOAT,[None,9])],
        [oh.make_tensor_value_info('score',TT.FLOAT,[None,1])],
        [nh.from_array(a[:,None].astype('float32'),'w'),nh.from_array(np.array([b],'float32'),'b')])
    m = oh.make_model(graph,opset_imports=[oh.make_opsetid('',13)],ir_version=8)
    onnx.checker.check_model(m)
    onnx.save(m,ROOT/'model/su.onnx')
    print(len(x),'aday satır, 400 yapay görüntü')


if __name__=='__main__':
    train()
