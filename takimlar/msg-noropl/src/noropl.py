"""MSG-NöroPL. No network downloads or calibration against the test targets."""
import argparse, json, os, time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/'model'
cv2.setNumThreads(1)

def session(path, core, cpu):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    providers = ['CPUExecutionProvider']
    if not cpu:
        if 'TIDLExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('TI Edge AI ortamını kontrol edin. TIDL bulunamadı.')
        providers.insert(0, ('TIDLExecutionProvider', dict(
            artifacts_folder=str(path/'fd'), core_number=str(core), debug_level='0')))
    model = ort.InferenceSession(str(path/'fd.onnx'),sess_options=options,providers=providers)
    model.disable_fallback()
    if not cpu and model.get_providers()[0] != 'TIDLExecutionProvider':
        raise RuntimeError('TIDL başlatılamadı')
    print(path.name, model.get_providers(), flush=True)
    return model

class Pipeline:
    def __init__(self, cpu):
        self.cpu = cpu
        self.net = session(MODEL,1,cpu)
        self.x = np.empty((1,3,224,224),'f4')
        self.y = np.empty(tuple(v if isinstance(v,int) else 1 for v in self.net.get_outputs()[0].shape),'f4')
        if self.y.size != 224**2:
            raise ValueError(self.y.shape)
        self.io = self.net.io_binding()
        self.io.bind_cpu_input(self.net.get_inputs()[0].name,self.x)
        self.io.bind_output(self.net.get_outputs()[0].name,'cpu',0,np.float32,self.y.shape,self.y.ctypes.data)
        self.width = json.loads((MODEL/'meta.json').read_text())['width']
        if self.width <= 0 or self.width % 32: raise ValueError('width')
        if not (MODEL/'seg/fd.onnx').is_file(): raise FileNotFoundError('seg/fd.onnx')
        else:
            from fast import labels
            from masks07 import tensor
            from native import quick
            self.seg = session(MODEL/'seg',2,cpu)
            self.cfg = json.loads((MODEL/'correction.json').read_text())
            if self.cfg['kind']!='patch' or not self.cfg['quality_passed']:
                raise ValueError('Maske düzeltme yapılandırması geçersiz')
            with np.load(MODEL/'weights.npz',allow_pickle=False) as a:
                self.weights = dict(a)
            self.labels, self.tensor, self.quick = labels, tensor, quick

    def depth(self,bgr):
        im = cv2.resize(bgr,(224,224),interpolation=cv2.INTER_CUBIC)
        np.multiply(im[:,:,::-1].transpose(2,0,1),np.float32(1/255),out=self.x[0])
        self.y.fill(np.nan)
        self.net.run_with_iobinding(self.io)
        if not np.isfinite(self.y).all():
            raise ValueError('Geçersiz tahmin')
        # Fixed calibration offset measured before evaluation on separate frames.
        z = self.y.reshape(224,224).copy()
        if not self.cpu:
            z += np.float32(0.0003216266632080078)
        return cv2.resize(z,(640,480),interpolation=cv2.INTER_LINEAR)

    def mask(self,rgb):
        out = self.seg.run(None,{'rgb':self.tensor(rgb,self.width)})
        return self.labels(out,self.width,self.cfg,self.weights)

    def predict(self,rgb):
        frame=cv2.resize(rgb,(640,480),interpolation=cv2.INTER_LINEAR)
        bgr = cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)
        z = self.depth(bgr)
        z = self.quick(z,self.mask(frame))
        return cv2.resize(z,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_LINEAR)

def evaluate(pipe):
    folder = Path(os.environ.get('TEST_SETI',ROOT/'test-seti'))
    dest = Path(os.environ.get('CIKTI_DIZINI',ROOT/'sonuclar'))
    dest.mkdir(parents=True,exist_ok=True)
    with np.load(folder/'oda.npz',allow_pickle=False) as f:
        rgb, mm = f['rgb'], f['mm']
    if rgb.dtype!=np.uint8 or mm.dtype!=np.uint16 or rgb.shape!=(*mm.shape,3) or mm.ndim!=3 or not len(rgb):
        raise ValueError('Test verisi biçimi geçersiz')
    pipe.predict(np.zeros_like(rgb[0]))
    elapsed, totals = [], np.zeros(5,np.float64)
    for frame, gt in zip(rgb,mm):
        t=time.perf_counter()
        pred=pipe.predict(frame)
        elapsed.append(1000*(time.perf_counter()-t))
        valid=gt>0
        truth=gt[valid].astype('f8')/1000
        p=pred[valid].astype('f8')
        if not len(p) or not np.isfinite(p).all():
            raise ValueError('Geçersiz kare')
        err=np.abs(p-truth)
        totals += [len(p), ((p>truth/1.25)&(p<truth*1.25)).sum(),err.sum(),(err**2).sum(),(err/truth).sum()]
    n,hits,absolute,squared,relative=totals
    result=dict(metrik_adi='delta1',metrik_degeri=hits/n,ornek_sayisi=len(rgb),
                fps=1000/np.mean(elapsed),gecikme_ort_ms=np.mean(elapsed),gecikme_p95_ms=np.percentile(elapsed,95),
                ek_metrikler=dict(mae_m=absolute/n,rmse_m=np.sqrt(squared/n),absrel=relative/n))
    payload=json.dumps(result,indent=2,allow_nan=False)
    (dest/'sonuc.json').write_text(payload+'\n')
    print(payload)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--canli',action='store_true')
    args=parser.parse_args()
    pipe=Pipeline(args.cpu)
    if args.canli:
        from stream import start
        start(ROOT/'src',pipe.depth,pipe.mask,{},lambda:None)
    else:
        evaluate(pipe)
