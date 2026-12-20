"""V11 CPU. Yalnız büyük rulman kutularında iç içe kenar denetimi."""
import sys,cv2 as cv,numpy as np,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from vision.runtime import detect as original,session,_single
def refine(im,d):
 l,t,r,b=d['bbox'];W,H=r-l,b-t
 if d['name']!='bearing' or W<.7*min(im.shape[:2]) or H<.6*W:return d
 g=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
 edges=cv.Canny(cv.GaussianBlur(g,(5,5),1),40,100)
 rings=[]
 for a in cv.findContours(edges,cv.RETR_LIST,cv.CHAIN_APPROX_NONE)[0]:
  x,y,w,h=cv.boundingRect(a)
  if not (.25*W<w<.85*W and .48*w<h<1.35*w and len(a)>w+h and l<x and x+w<r and t<y and y+h<b):continue
  (cx,cy),(u,v),angle=cv.fitEllipse(a)
  if abs(cx-(l+r)/2)>.16*W or abs(cy-(t+b)/2)>.16*H or not .76<u*v/(w*h)<1.25:continue
  rings.append((w,h,cx,cy,x,y))
 for w,h,cx,cy,x,y in sorted(rings,reverse=True):
  inner=[i for i,j,c,e,_,_ in rings if .4*w<i<.92*w and .4*h<j<.95*h and np.hypot(c-cx,e-cy)<.08*w]
  if inner and max(inner)-min(inner)>.1*w:
   return dict(d,bbox=[x,y,x+w,y+h],center=[x+w/2,y+h/2],raw_bbox=d['bbox'])
 return d
def detect(net,im,threshold=.5):
 return [refine(im,d) for d in original(net,im,threshold)]
def inspect(net,im):
 accepted=detect(net,im)
 review=[]
 if not accepted:
  h,w=im.shape[:2];margin=h//8
  if margin and h>w:
   alt=_single(net,im[margin:h-margin],.2)
   for a in _single(net,im,.2):
    if a['name']!='bearing':continue
    x,y,r,b=a['bbox']
    for z in alt:
     if z['name']!='bearing':continue
     X,Y,R,B=z['bbox'];Y+=margin;B+=margin
     i=max(0,min(r,R)-max(x,X))*max(0,min(b,B)-max(y,Y))
     if i>.45*((r-x)*(b-y)+(R-X)*(B-Y)):
      review.append(dict(a,action='RECHECK',second_confidence=z['confidence']));break
 return {'accepted':accepted,'review':review}
if __name__=='__main__':
 net=session(str(Path(__file__).with_name('v11.onnx')))
 print(json.dumps({Path(f).name:inspect(net,cv.imread(f)) for f in sys.argv[1:]},indent=2))
