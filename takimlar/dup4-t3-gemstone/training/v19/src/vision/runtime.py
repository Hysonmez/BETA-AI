"""Yerel OpenCV DNN çıkarımı. V13 CPU denemesi."""

import cv2 as cv, numpy as np, time, json, argparse, os, hashlib
from pathlib import Path
NAMES=['shaft','bearing','washer','circlip','cover']
def prep(img):
    h,w=img.shape[:2];r=min(320/w,320/h)
    a,b=round(w*r),round(h*r);x,y=(320-a)//2,(320-b)//2
    out=np.full((320,320,3),114,np.uint8)
    out[y:y+b,x:x+a]=cv.resize(img,(a,b))
    return cv.dnn.blobFromImage(out,1/255,swapRB=True),(x,y,a/w,b/h)
class LocalModel:
    def __init__(self,path):
        self.net=cv.dnn.readNetFromONNX(str(path))
        self.net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
    def forward(self,data):
        self.net.setInput(data)
        return self.net.forward()
def session(model):
    return LocalModel(model)
def _single(s,img,threshold=.25):
    data,(x,y,sx,sy)=prep(img);h,w=img.shape[:2]
    raw=s.forward(data)
    if raw.shape!=(1,9,2100):raise ValueError(raw.shape)
    result=[]
    for k,name in enumerate(NAMES):
        rows=raw[0].T
        rows=rows[(rows[:,4:].argmax(1)==k)&(rows[:,k+4]>=threshold)]
        if not len(rows):continue
        boxes=rows[:,:4].copy();boxes[:,:2]-=boxes[:,2:]/2
        for i in np.asarray(cv.dnn.NMSBoxes(boxes.tolist(),rows[:,k+4].tolist(),threshold,.45)).flatten():
            a,b,c,d=boxes[i]
            l,t,r,q=map(round,[(a-x)/sx,(b-y)/sy,(a+c-x)/sx,(b+d-y)/sy])
            l,t,r,q=max(0,l),max(0,t),min(w,r),min(h,q)
            if r<=l or q<=t:continue
            gray=cv.cvtColor(img[t:q,l:r],cv.COLOR_BGR2GRAY)
            edges=cv.Canny(gray,45,130);pts=cv.findNonZero(edges)
            angle=None
            if name=='shaft' and pts is not None and len(pts)>12:
                _,v,e=cv.PCACompute2(pts.reshape(-1,2).astype('float32'),mean=None)
                if e[0,0]>2*e[1,0]:angle=round(float(np.degrees(np.arctan2(v[0,1],v[0,0]))%180),2)
            result.append(dict(name=name,bbox=[l,t,r,q],center=[(l+r)/2,(t+q)/2],axis_deg=angle,confidence=float(rows[i,k+4])))
    return result

def detect(s,img,threshold=.5):
    """Tek yakın plan parçayı ikinci ölçekte doğrula."""
    h,w=img.shape[:2]
    if min(h,w)<2: raise ValueError("Kare çok küçük")
    base=_single(s,img,threshold)
    def large(d):
        l,t,r,b=d["bbox"]
        return (r-l)*(b-t)>=.32*h*w
    if base and (len(base)!=1 or base[0]["name"]!="cover" or not large(base[0])):
        return base
    a,b=w//2,h//2
    x,y=(w-a)//2,(h-b)//2
    tile=cv.resize(img,(a,b),interpolation=cv.INTER_AREA)
    view=cv.copyMakeBorder(tile,y,h-b-y,x,w-a-x,cv.BORDER_CONSTANT,value=tuple(map(int,img[0,0])))
    alt=_single(s,view,max(.85,threshold))
    if len(alt)!=1 or alt[0]["name"]!="circlip": return base
    d=alt[0]
    l,t,r,q=d["bbox"]
    if l<x-.04*a or r>x+1.04*a or t<y-.04*b or q>y+1.04*b:return base
    l,r=[min(w,max(0,round((i-x)*w/a))) for i in (l,r)]
    t,q=[min(h,max(0,round((i-y)*h/b))) for i in (t,q)]
    d=dict(d,bbox=[l,t,r,q],center=[(l+r)/2,(t+q)/2])
    if not large(d):return base
    if base:
        L,T,R,Q=base[0]["bbox"]
        inter=max(0,min(r,R)-max(l,L))*max(0,min(q,Q)-max(t,T))
        if inter<.5*((R-L)*(Q-T)+(r-l)*(q-t)-inter):return base
    return [d]
