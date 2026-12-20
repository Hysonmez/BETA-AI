import numpy as np,cv2
def tensor(rgb,w):
 x=cv2.resize(rgb,(w,3*w//4))
 return np.ascontiguousarray(x.transpose(2,0,1)[None],dtype='f4')/255
def decode(outputs,w,weights=None):
 groups=[];h=w*3//4
 for z,stride in zip(outputs[:3],(8,16,32)):
  if z.shape!=(1,176,h//stride,w//stride):raise ValueError(z.shape)
  a=z[0];conf=a[64:144].max(0);y,x=np.where(conf> -1.09861229)
  if not len(y):continue
  q=a[:,y,x].T;cls=q[:,64:144].argmax(1)
  r=q[:,:64].reshape(-1,4,16);u=np.exp(r-r.max(-1,keepdims=True))
  d=(u@np.arange(16,dtype='f4'))/u.sum(-1)
  box=np.column_stack([x+.5-d[:,0],y+.5-d[:,1],x+.5+d[:,2],y+.5+d[:,3]])*(stride*640/w)
  groups.append(np.column_stack((box,conf[y,x],cls,q[:,144:])))
 lab=np.zeros((480,640),'u1')
 if not groups:return lab
 m=np.vstack(groups);ids=np.argsort(-m[:,4])[:30000];order=[]
 while ids.size and len(order)<50:
  k=ids[0];order.append(k);ids=ids[1:]
  a=m[k,:4];b=m[ids,:4]
  inter=np.maximum(0,np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2])).prod(1)
  union=(a[2:]-a[:2]).prod()+(b[:,2:]-b[:,:2]).prod(1)-inter
  ids=ids[(m[ids,5]!=m[k,5])|(inter<=.7*union)]
 proto=outputs[3][0]
 if weights is not None:return roi_masks(lab,m[order],proto,weights)
 masks=m[order,6:].astype('f4')@proto.reshape(32,-1)
 for j,k in enumerate(order):
  x,y,X,Y=np.ceil(m[k,:4].clip(0,[640,480,640,480])).astype(int)
  if X<=x or Y<=y:continue
  z=cv2.resize(masks[j].reshape(proto.shape[1:]),(640,480))[y:Y,x:X]
  dst=lab[y:Y,x:X];take=(z>0)&(dst==0)
  if take.sum()>=40:dst[take]=j+1
 return lab
def iou(a,b):
 u=((a>0)|(b>0)).sum()
 return float(((a>0)&(b>0)).sum()/u) if u else None

def roi_masks(lab,det,proto,weights):
 # Push mask coefficients through the fixed linear projection before sampling.
 c=det[:,6:].astype('f4')
 wc=c@weights['w'];bc=(c@weights['bias']).ravel()
 _,h,w=proto.shape
 pad=np.pad(proto,((0,0),(1,1),(1,1)),mode='edge')
 for j,row in enumerate(det):
  x,y,X,Y=np.ceil(row[:4].clip(0,[640,480,640,480])).astype(int)
  if X<=x or Y<=y:continue
  l=max(0,x*w//640-1);r=min(w,X*w//640+2)
  t=max(0,y*h//480-1);b=min(h,Y*h//480+2)
  u=proto[:,t:b,l:r]
  blocks=[u,np.maximum(u,0),np.maximum(u-.6,0)]
  blocks.extend(pad[:,t+i:b+i,l+k:r+k] for i in range(3) for k in range(3) if (i,k)!=(1,1))
  v=wc[j]
  # Sum separate tensor views without materializing the full patch feature map.
  z=np.full((b-t,r-l),bc[j],dtype='f4')
  for idx,block in enumerate(blocks):
   z+=np.einsum('c,chw->hw',v[idx*32:idx*32+32],block)
  for k in range(3):
   if l<=k<r:z[:,k-l]+=v[352+k]
   if t<=k<b:z[k-t]+=v[355+k]
   if l<=w-1-k<r:z[:,w-1-k-l]+=v[358+k]
   if t<=h-1-k<b:z[h-1-k-t]+=v[361+k]
  full=np.zeros((h,w),'f4');full[t:b,l:r]=z
  dst=lab[y:Y,x:X]
  take=(cv2.resize(full,(640,480))[y:Y,x:X]>0)&(dst==0)
  if take.sum()>=40:dst[take]=j+1
 return lab
