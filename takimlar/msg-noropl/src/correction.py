import numpy as np
def part(x,i):
 return x[:,64:144] if i!=3 else x
def coefficients(pairs):
 params={}
 for i in (0,2,3):
  t,f=[np.concatenate([part(a[j][i],i)[0].reshape(32 if i==3 else 80,-1) for a in pairs],axis=1).astype('f8') for j in (0,1)]
  x=t.mean(1);y=f.mean(1)
  slope=(((t-x[:,None])*(f-y[:,None])).mean(1)+.001)/(t.var(1)+.001)
  slope=slope.clip(.25,4.)
  params[str(i)]=dict(gain=slope.tolist(),bias=(y-x*slope).tolist(),shift=(y-x).tolist())
 return params
def adjust(raw,params,mode='affine'):
 out=list(raw)
 for key,p in params.items():
  i=int(key);out[i]=raw[i].copy();a=part(out[i],i)
  if mode=='affine':a*=np.array(p['gain'],'f4')[None,:,None,None]
  a+=np.array(p['bias' if mode=='affine' else 'shift'],'f4')[None,:,None,None]
 return out

def features(t,kind):
 x=t.reshape(32,-1)
 import cv2
 if kind=='hinge':
  return np.concatenate([x]+[np.maximum(0,x-s) for s in (-.2,0.,.25,.75,1.5,3.)])
 if kind not in ('local','multi','patch','patchplus'):raise ValueError(kind)
 h,w=t.shape[-2:]
 def blur(a,n):
  return cv2.blur(np.ascontiguousarray(a.reshape(32,h,w).transpose(1,2,0)),(n,n)).transpose(2,0,1).reshape(32,-1)
 cols=[x,np.maximum(x,0),np.maximum(x-.6,0)]
 if kind in ('patch','patchplus'):
  pad=np.pad(t[0],((0,0),(1,1),(1,1)),mode='edge')
  cols.extend(pad[:,a:a+h,b:b+w].reshape(32,-1) for a in range(3) for b in range(3) if (a,b)!=(1,1))
 else:cols.append(blur(x,3))
 if kind in ('multi','patchplus'):
  cols.extend([blur(x,7),blur(np.maximum(x,0),3),np.maximum(x-.2,0),np.maximum(x-1.8,0),np.maximum(x+.2,0)])
  cols.append(np.maximum(blur(x,3),0))
 yy,xx=np.indices((h,w))
 for d in (xx,yy,w-1-xx,h-1-yy):
  cols.extend([(d==v).reshape(1,-1) for v in (0,1,2)])
 return np.concatenate(cols).astype('f4',copy=False)

def fit(pairs,kind):
 # Accumulate normal equations one frame at a time.
 gram=0.;rhs=0.;count=0
 for t,f in pairs:
  v=features(t[3],kind)
  x=np.vstack([v,np.ones((1,v.shape[1]),'f4')]).astype('f8')
  y=f[3].reshape(32,-1).astype('f8')
  gram+=x@x.T;rhs+=x@y.T;count+=x.shape[1]
 gram.flat[::len(gram)+1]+=count*.0001
 gram[-1,-1]=count
 coef=np.linalg.solve(gram,rhs).T.astype('f4')
 return dict(w=coef[:,:-1].copy(),bias=coef[:,-1:].copy())

def apply(raw,params,kind,weights):
 if kind=='affine':return adjust(raw,params)
 out=adjust(raw,{k:v for k,v in params.items() if k!='3'})
 z=weights['w']@features(raw[3],kind)
 z+=weights['bias']
 out[3]=z.reshape(raw[3].shape)
 return out
