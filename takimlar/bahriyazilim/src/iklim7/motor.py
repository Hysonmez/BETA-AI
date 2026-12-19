from pathlib import Path
KOK = Path(__file__).resolve().parents[2]
CPU = 'CPUExecutionProvider'


class Cnn:
    """Yalnız ONNX CPU. Görüntü ağı ayrıca TIDL8 kullanabilir."""
    def __init__(self):
        import numpy as np
        import onnxruntime as ort
        self.np = np
        self.sayac = 0
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        path = KOK/'model/iklim7/cnn-dense.onnx'
        self.oturum = ort.InferenceSession(str(path), sess_options=opt, providers=[CPU])

    def __call__(self, x):
        a = self.np.ascontiguousarray(self.np.asarray(x, dtype=self.np.float32).T).reshape(1,2,1,10)
        y = self.oturum.run(None, {'x': a})[0]
        if y.shape != (1,4) or not self.np.isfinite(y).all():
            raise RuntimeError('Geçersiz CNN çıktısı')
        self.sayac += 1
        return y[0].tolist()
