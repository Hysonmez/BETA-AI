import json,sys
from pathlib import Path
import numpy as np,torch
from ultralytics import YOLO
torch.set_num_threads(4)
def iou(a,b):
 lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:])
 area=np.prod(np.maximum(0,hi-lo))
 return area/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-area+1e-9)
def score(c):
 t,p,n=map(int,c)
 return dict(TP=t,FP=p,FN=n,precision=t/max(1,t+p),recall=t/max(1,t+n),F1=2*t/max(1,2*t+p+n))
def measure(weights,split='val',conf=.25):
 m=YOLO(str(weights),task='detect')
 counts=np.zeros((5,3),int)
 rows={}
 for file in sorted(Path('data/images/'+split).glob('*.jpg')):
  r=m.predict(str(file),imgsz=416,conf=conf,iou=.5,rect=False,device='cpu',verbose=False)[0]
  h,w=r.orig_shape; gt=[]
  for line in (Path('data/labels/'+split)/(file.stem+'.txt')).read_text().splitlines():
   k,x,y,u,v=map(float,line.split());gt.append((int(k),np.array([x-u/2,y-v/2,x+u/2,y+v/2])*[w,h,w,h]))
  rows[file.name]=r.boxes.data.tolist()
  for pred in sorted(r.boxes.data.numpy(),key=lambda p:-p[4]):
   k=int(pred[5]);s,j=max(((iou(pred[:4],b),j) for j,(c,b) in enumerate(gt) if c==k),default=(0,None))
   if s>=.5:counts[k,0]+=1;gt.pop(j)
   else:counts[k,1]+=1
  for k,_ in gt:counts[k,2]+=1
 result={'all':score(counts.sum(0)),**{m.names[i]:score(c) for i,c in enumerate(counts)}}
 print(weights,result)
 Path(Path(weights).name+f'.{split}.{conf}.json').write_text(json.dumps(dict(metrics=result,predictions=rows),indent=2))
 return result
if __name__=='__main__':
 for arg in sys.argv[3:]:measure(arg,sys.argv[1],float(sys.argv[2]))
