"""Strip-wise CNN inference. TIDL is explicit and never silently falls back."""
import os, math, time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from girdi import tensor
ROOT=Path(__file__).resolve().parents[1]

from statistics import median
_ROWS = np.arange(192)[:,None]
_COLS = np.arange(10)
_OFFSET = np.arange(-3,4)[:,None]
_PAIRS = {n:np.triu_indices(n,1) for n in range(5,11)}


def locate(z):
    # Reject ambiguous bands. Estimate the height at the middle of the field.
    z=np.asarray(z).reshape(192,10)
    if not np.isfinite(z).all():
        raise ValueError('Model çıktısı sonlu değil')
    v=z.copy()
    v[:6]=v[186:]=-1000
    peaks=v.argmax(0)
    top=v[peaks,_COLS]
    alt=np.where(abs(_ROWS-peaks)>11,v,-1000).max(0)
    valid=(top>0.6)&((alt<0)|(top-alt>2.0))
    quality=round(float(np.median(1/(1+np.exp(-top.clip(-30,30))))),4)
    if valid.sum()<5:
        return None,quality,'Birden çok çizgi görünüyor' if (alt>0).sum()>=5 else 'Su çizgisi seçilemiyor'
    # The old full-height weights were zero outside this seven-row window.
    # Clamp peaks in rejected columns before indexing. They never vote.
    rows=np.maximum(peaks, 3)+_OFFSET
    prob=np.exp((v[rows,_COLS]-top).clip(-60,0))
    # Training targets peak at the first water row centre (contour+0.5 in
    # row-index units). The boundary itself is half a row above that centre.
    y=((rows*prob).sum(0)/prob.sum(0))[valid]-.5
    x=_COLS[valid]-4.5
    i,j=_PAIRS[len(x)]
    slope=median(((y[i]-y[j])/(x[i]-x[j])).tolist())
    projected=y-slope*x
    intercept=median(projected.tolist())
    residual=abs(y-intercept-slope*x)
    ok=residual<=3.
    if len(y)>=8 and np.ptp(y)<=22 and median(residual.tolist())>2.5:
        return float(np.mean(y)),quality,''
    if ok.sum()<5 or abs(slope)>4 or x[ok][-1]-x[ok][0]<4:
        return None,quality,'Şeritler uyuşmuyor'
    return median(projected[ok].tolist()),quality,''


class CNN:
    filename = "aquanet.onnx"
    prefix = ""
    def __init__(self,mode):
        if mode not in ('cpu','tidl8','tidl16'):
            raise ValueError('Bilinmeyen motor')
        self.mode=mode
        self.calls=0
        self.ms=0.
        self.path=ROOT/'model'/self.filename
        providers=['CPUExecutionProvider']
        opts=[{}]
        if mode!='cpu':
            art=ROOT/'model'/(self.prefix+mode)
            if 'TIDLExecutionProvider' not in ort.get_available_providers() or not (art/'subgraph_0_tidl_net.bin').is_file():
                raise RuntimeError('TIDL sağlayıcısı veya model dosyaları yok. CPU için AQUA_MOTOR=cpu seçin.')
            providers.insert(0,'TIDLExecutionProvider')
            opts.insert(0,dict(artifacts_folder=str(art),debug_level=int(os.getenv('AQUA_DEBUG','0'))))
        so=ort.SessionOptions()
        so.intra_op_num_threads=so.inter_op_num_threads=1
        self.net=ort.InferenceSession(str(self.path),sess_options=so,providers=providers,provider_options=opts)
        self.net.disable_fallback()
        if self.net.get_providers()[0]!=providers[0]:
            raise RuntimeError('İstenen motor açılamadı')

    def prepare(self,rgb):
        return tensor(rgb),None

    def decode(self,z,context):
        return locate(z)

    def measure(self,rgb,span):
        if not 0<span<=200:
            raise ValueError('Geçersiz yükseklik')
        t0=time.perf_counter_ns()
        x,context=self.prepare(rgb)
        t1=time.perf_counter_ns()
        z=self.infer(x)
        t2=time.perf_counter_ns()
        y,p,msg=self.decode(z,context)
        self.stage_ms=((t1-t0)/1e6,(t2-t1)/1e6,(time.perf_counter_ns()-t2)/1e6)
        return (None if y is None else float((1-y/192)*span)),p,msg

    def infer(self,x):
        t=time.perf_counter()
        z=self.net.run(None,{'x':x})[0]
        self.ms=round((time.perf_counter()-t)*1000,3)
        if self.mode!='cpu':
            stats=self.net.get_TI_benchmark_data()
            keys=[k for k in stats if 'subgraph_' in k and k.endswith('_proc_end')]
            if len(keys)!=1 or stats[keys[0]]<=stats.get(keys[0][:-3]+'start',math.inf):
                raise RuntimeError('TIDL işlem sayacı doğrulanamadı')
        self.calls+=1
        return z
