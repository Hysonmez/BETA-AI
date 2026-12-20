"""Tek YOLO11n modeli, OpenCV DNN, 320x320. İlave geometri yok."""
from pathlib import Path
import cv2 as cv
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from vision.runtime import session,_single
def load():
 return session(str(Path(__file__).resolve().with_name('v19_best.onnx')))
def resolve(ds,shape):
 # Yalnız tek parçalı yakın planlarda çelişen iki sınıfı karşılaştır.
 if len(ds)!=2 or {d['name'] for d in ds}!={'circlip','cover'}:return ds
 high,low=sorted(ds,key=lambda d:-d['confidence'])
 x,y,r,b=high['bbox'];X,Y,R,B=low['bbox']
 i=max(0,min(r,R)-max(x,X))*max(0,min(b,B)-max(y,Y))
 union=(r-x)*(b-y)+(R-X)*(B-Y)-i
 if i>=.8*union and i>=.35*shape[0]*shape[1] and high['confidence']-low['confidence']>=.25:return [high]
 return ds
def predict(model,frame):
 if frame is None:raise ValueError('Görüntü okunamadı')
 return _single(model,frame,.5)
if __name__=='__main__':
 cv.setNumThreads(1)
 net=load()
 result={}
 for f in sys.argv[1:]:
  im=cv.imread(f);raw=predict(net,im)
  result[f]=dict(raw=raw,filtered=resolve(raw,im.shape))
 print(json.dumps(result,indent=2))
