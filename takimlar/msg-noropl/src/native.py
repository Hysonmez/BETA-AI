import ctypes as ct,cv2,numpy as np
from pathlib import Path
from fast import edge
lib=Path(__file__).with_name('edge.so')
fn=None
if lib.exists():
 fn=ct.CDLL(str(lib.resolve())).refine
 fn.argtypes=[ct.c_void_p]*4;fn.restype=None
def quick(z,lab):
 if fn is None:return edge(z,lab)
 if z.shape!=(480,640) or lab.shape!=z.shape or z.dtype!=np.float32 or lab.dtype!=np.uint8:raise ValueError('layout')
 z=np.ascontiguousarray(z);lab=np.ascontiguousarray(lab)
 band=cv2.morphologyEx(lab,cv2.MORPH_GRADIENT,np.ones((7,7),'u1'))
 out=z.copy()
 fn(z.ctypes.data,lab.ctypes.data,band.ctypes.data,out.ctypes.data)
 return out
