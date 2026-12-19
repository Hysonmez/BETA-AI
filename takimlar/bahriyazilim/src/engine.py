"""ONNX CPU or explicit TI provider. No silent provider substitution."""
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from .estimators import scale
ROOT=Path(__file__).resolve().parents[1]
class Engine:
    def __init__(self,motor='cpu',correct_offset=False):
        if motor not in ('cpu','tidl8','tidl16'):raise ValueError(motor)
        self.motor=motor
        with np.load(ROOT/'model/normal.npz') as p:self.p=dict(p)
        so=ort.SessionOptions();so.intra_op_num_threads=so.inter_op_num_threads=1
        provider=['CPUExecutionProvider'];options=[{}]
        if motor!='cpu':
            path=ROOT/'model'/motor
            if 'TIDLExecutionProvider' not in ort.get_available_providers() or not list(path.glob('*_net.bin')):
                raise RuntimeError('İstenen TIDL paketi veya kart sağlayıcısı bulunamadı')
            provider.insert(0,'TIDLExecutionProvider')
            options.insert(0,dict(artifacts_folder=str(path),debug_level=0))
        self.path=ROOT/'model'/('stabil.onnx' if motor=='cpu' else 'stabil-ti.onnx')
        self.s=ort.InferenceSession(str(self.path),sess_options=so,providers=provider,provider_options=options)
        self.s.disable_fallback()
        if self.s.get_providers()[0]!=provider[0]:raise RuntimeError('Sağlayıcı değişti')
        self.offset=None
        if correct_offset:
            if motor!='tidl16':raise ValueError('Ofset yalnız TIDL16 için')
            probe=np.broadcast_to(self.p['mu'],(8,32)).astype('f')
            self.offset=(self.one(probe)-Engine('cpu').one(probe)).astype('f')
    def one(self,x):
        a=scale(x,self.p)
        if self.motor!='cpu':
            a=np.repeat(np.maximum(np.concatenate([a,-a],0),0)[:,None,:]*32,16,axis=1)
        else:
            a=a[:,None,:]
        out=self.s.run(None,{'x':a[None]})[0].reshape(3,2)*self.p['ys']
        if self.offset is not None:out=out-self.offset
        if not np.isfinite(out).all():raise ValueError('Sonlu olmayan tahmin')
        return out
    def bench(self,x):
        for a in x[:10]:self.one(a)
        ms=[];out=[]
        for a in x:
            start=time.perf_counter_ns();out.append(self.one(a))
            ms.append((time.perf_counter_ns()-start)*1e-6)
        return np.stack(out),np.array(ms)
