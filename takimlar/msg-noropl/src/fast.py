import numpy as np,cv2
from masks07 import decode
from correction import adjust
def labels(y,w,cfg,weights):
 return decode(adjust(y,{k:v for k,v in cfg['params'].items() if k!='3'}),w,weights)
def edge(z,lab):
 # Use local depth on either side of an instance boundary.
 out=z.copy()
 band=cv2.morphologyEx(lab,cv2.MORPH_GRADIENT,np.ones((7,7),'u1'))
 y,x=np.nonzero(band)
 if not len(y):return out
 key=lab[y,x];current=z[y,x]
 a=np.zeros_like(current);b=np.zeros_like(a);na=np.zeros_like(a);nb=np.zeros_like(a)
 for dy,dx in [(0,9),(0,-9),(9,0),(-9,0),(7,7),(-7,7),(7,-7),(-7,-7)]:
  iy=(y+dy).clip(0,479);ix=(x+dx).clip(0,639)
  same=lab[iy,ix]==key
  d=z[iy,ix]
  a+=d*same;b+=d*(~same);na+=same;nb+=~same
 a/=np.maximum(na,1);b/=np.maximum(nb,1)
 ok=(na>=2)&(nb>=2)&(abs(a-b)>.12)&(abs(a-b)<2)&(abs(a-current)<.6)
 out[y,x]=current+np.where(ok,np.clip(.8*(a-current),-.25,.25),0)
 return out
