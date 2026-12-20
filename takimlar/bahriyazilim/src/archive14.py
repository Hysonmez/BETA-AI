from .bulk14 import extract,best
import numpy as np

class Archive:
    """Select one velocity packet per completed window. CPU is the default.
    Input tuples are (relative times, velocity matrix, gyro RMS vector).
    Callers must provide motion and velocity in the same frame as the DMIAN data.
    """
    def __init__(self):
        import onnxruntime as ort
        from .task import ROOT
        with np.load(ROOT/'model/quality11.npz',allow_pickle=False) as w:
            self.scale=w['scale']
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=opt.inter_op_num_threads=1
        self.net=ort.InferenceSession(str(ROOT/'model/bulk14.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
        self.net.disable_fallback()

    def choose(self,windows):
        from .quality11 import _times
        data=[]
        for t,v,g in windows:
            if len(_times(t))!=len(v):
                raise ValueError('time mismatch')
            data.append((v,g))
        if not data:
            return []
        a=extract(data,self.scale)
        n=len(a)
        padded=np.zeros(((n+255)//256*256,48),dtype='f')
        padded[:n]=a*16
        x=np.ascontiguousarray(padded.reshape(-1,16,16,48).transpose(0,3,1,2))
        p=np.concatenate([self.net.run(None,{'x':v[None]})[0][0,0].ravel() for v in x])
        return best(p[:n],[len(v) for v,g in data])
