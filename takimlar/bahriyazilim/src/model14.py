"""Four past lags x twenty times. Every cell represents a real past feature."""
import numpy as np
from .task import ROOT
from .quality11 import LIMIT

LAGS=np.array([1,2,4,8])
J=np.arange(20)
H=J[None,:]-LAGS[:,None]
OLD=np.maximum(0,H)
VALID=H>=0

def training_layout(g):
    a=np.asarray(g,dtype=np.float32)
    if a.ndim!=3 or a.shape[1:]!=(20,3) or not np.isfinite(a).all() or np.max(np.abs(a))>1000:
        raise ValueError('expected N x 20 x 3 gyro')
    p=np.sum(a*a,-1)
    s=np.sqrt(.04+p.mean(-1,keepdims=True))
    u=a/s[...,None]
    prev=u[:,OLD,:]
    now=u[:,None,:,:]
    target=(len(u),4,20)
    def spread(x):
        return np.broadcast_to(x,target)
    r=np.sqrt(p)
    features=[spread((r/s)[:,None,:]),spread(np.log(s)[:,None,:]),
              spread(np.log1p(r)[:,None,:]),spread((r<=LIMIT)[:,None,:]),
              (now*prev).sum(-1)*VALID,np.sqrt(np.sum((now-prev)**2,-1))*VALID,
              spread(VALID),spread((LAGS[:,None]/8.).astype('f'))]
    x=np.stack(features,1).clip(-6.,6.).astype('f')
    return np.ascontiguousarray(x*8.),s

def encode(g):
    x,s=training_layout(g)
    paired=x.reshape(-1,8,4,10,2).transpose(0,1,4,2,3).reshape(-1,16,4,10)
    return np.ascontiguousarray(paired),s

def decode(y,s):
    raw=np.asarray(y,dtype=float).reshape(-1,30)
    size=np.asarray(s,dtype=float).reshape(-1,1)
    if len(raw)!=len(size) or not np.isfinite(raw).all() or not np.isfinite(size).all() or np.any(size<=0):
        raise ValueError('invalid neural forecast')
    # Log-scale regression, probability logits, and learned conditional 90th percentile.
    mu=np.expm1(np.clip(raw[:,:10]/4,0,4))*size
    prob=1./(1+np.exp(-np.clip(raw[:,10:20],-25,25)))
    q=np.expm1(np.clip(raw[:,20:]/4,0,4))*size
    return mu,prob,np.maximum(q,mu)

class Net:
    def __init__(self,engine='cpu',profile=None):
        import onnxruntime as ort
        if engine not in ('cpu','tidl8','tidl16'):
            raise ValueError('unsupported engine')
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        if profile is not None:
            opt.enable_profiling=True
            opt.profile_file_prefix=str(profile)
        ep=['CPUExecutionProvider']
        options=[{}]
        if engine!='cpu':
            folder=ROOT/'model'/('wave14-'+engine)
            if 'TIDLExecutionProvider' not in ort.get_available_providers() or not list(folder.glob('*_net.bin')):
                raise RuntimeError('TI runtime or artifacts missing')
            ep.insert(0,'TIDLExecutionProvider')
            options.insert(0,dict(artifacts_folder=str(folder),debug_level=int(profile is not None)))
        self.net=ort.InferenceSession(str(ROOT/'model/wave14.onnx'),sess_options=opt,providers=ep,provider_options=options)
        self.net.disable_fallback()
        self.provider=ep[0]
        if self.net.get_providers()[0]!=self.provider:
            raise RuntimeError('unexpected provider')

    def infer(self,x):
        out=self.net.run(None,{'x':x})[0]
        if out.shape!=(1,30,1,1) or not np.isfinite(out).all():
            raise RuntimeError('bad output')
        return out.ravel()

    def predict(self,g):
        x,s=single(g)
        return np.stack([a[0] for a in decode(self.infer(x),s)])

def single(g):
    """Specialized batch-one path. No padding or learned state in preprocessing."""
    g=np.asarray(g,dtype=np.float32)
    if g.shape!=(20,3) or not np.isfinite(g).all() or np.max(np.abs(g))>1000:
        raise ValueError('expected 20 x 3 gyro')
    p=np.sum(g*g,axis=-1)
    s=np.sqrt(np.float32(.04)+p.mean())
    u=g/s
    prev=u[OLD]
    r=np.sqrt(p)
    a=np.empty((8,4,20),dtype='f')
    a[0]=r/s
    a[1]=np.log(s)
    a[2]=np.log1p(r)
    a[3]=r<=LIMIT
    a[4]=(u*prev).sum(-1)*VALID
    a[5]=np.sqrt(np.sum((u-prev)**2,-1))*VALID
    a[6]=VALID
    a[7]=LAGS[:,None]*.125
    np.clip(a,-6,6,out=a)
    a*=8
    return a.reshape(8,4,10,2).transpose(0,3,1,2).reshape(1,16,4,10),s
