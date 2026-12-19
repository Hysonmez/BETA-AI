"""Champion timing model with delayed vessel calibration and optional TIDL execution."""
from .task import ROOT,encode,vector_forecast
from .reliable import RULE
import numpy as np,json
class Stable:
    def __init__(self,motor='cpu',layout='wide'):
        if layout not in ('stable','wide'):raise ValueError('layout')
        self.layout=layout
        import onnxruntime as ort
        self.motor=motor
        if motor not in ('cpu','tidl8','tidl16'):raise ValueError('motor')
        self.cfg=json.loads(RULE.read_text())
        with np.load(ROOT/'model/task.npz') as d:
            self.w=d['w'];self.mix=float(d['weight']);self.margin=float(d['blend_threshold'])
            if d['blend_mode'].item()!='rank':raise ValueError('policy')
        opts=ort.SessionOptions();opts.intra_op_num_threads=opts.inter_op_num_threads=1
        providers=['CPUExecutionProvider'];args=[{}]
        model=ROOT/'model/task.onnx'
        if motor!='cpu':
            model=ROOT/'model'/(layout+'08.onnx')
            path=ROOT/'model'/(layout+'-'+motor)
            if 'TIDLExecutionProvider' not in ort.get_available_providers() or not list(path.glob('*_net.bin')):
                raise RuntimeError('TIDL unavailable')
            providers.insert(0,'TIDLExecutionProvider')
            args.insert(0,dict(artifacts_folder=str(path),debug_level=0))
        self.net=ort.InferenceSession(str(model),sess_options=opts,providers=providers,provider_options=args)
        self.net.disable_fallback()
        if self.net.get_providers()[0]!=providers[0]:raise RuntimeError('wrong execution provider')
    def prepare(self,x):
        if self.motor=='cpu':return x
        u=np.maximum(np.concatenate([x,-x],axis=-1),0)*16
        return np.broadcast_to(u[...,None,None],u.shape+(4,4)).copy()
    def decode(self,y):
        return y if self.motor=='cpu' else np.logaddexp(0,y[:,:10,0,0])
    def scores(self,g):
        x,s=encode(g)
        y=self.decode(self.net.run(None,{'x':self.prepare(x[None])})[0])[0]
        if y.shape!=(10,) or not np.isfinite(y).all():raise ValueError('prediction')
        return np.maximum(0,self.mix*y*s+(1-self.mix)*vector_forecast(g,self.w)),float(s[0])
    def choose(self,g,j,cap=9):
        y,s=self.scores(g)
        return j==cap or y[0]<=min(y[1:cap-j+1])+self.margin*s,float(y[0])
