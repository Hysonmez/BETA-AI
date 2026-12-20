from statistics import median
from merkez import session,detect as base,Path,cv,sys,json
from vision.runtime import _single
def iou(a,b):
 x,y,r,s=a;l,t,u,v=b
 i=max(0,min(r,u)-max(x,l))*max(0,min(s,v)-max(y,t))
 return i/max(1,(r-x)*(s-y)+(u-l)*(v-t)-i)
def remap(d,box):
 x,y,r,s=box
 return dict(d,bbox=box,center=[(x+r)/2,(y+s)/2])
def match(d,other):
 return max([z for z in other if z['name']==d['name'] and iou(z['bbox'],d['bbox'])>=.5],key=lambda z:z['confidence'],default=None)
def edge_shafts(net,im):
 # İki zıt yönde görülen bitişik mil parçalarını özgün koordinatlara al.
 h,w=im.shape[:2]
 def rotate(k):
  for z in _single(net,cv.rotate(im,k),.6):
   if z['name']!='shaft':continue
   x,y,u,v=z['bbox']
   yield remap(z,[y,h-u,v,h-x] if k==0 else [w-v,x,w-y,u])
 cw=list(rotate(0))
 if not cw:return []
 cc=list(rotate(2));out=[]
 for a in cw:
  for b in cc:
   x,y,r,t=a['bbox'];X,Y,R,T=b['bbox']
   if min(t-y,T-Y)<.9*max(r-x,R-X):continue
   if min(r,R)-max(x,X)<.25*min(r-x,R-X):continue
   if max(y,Y)-min(t,T)>.8*max(r-x,R-X):continue
   box=[min(x,X),min(y,Y),max(r,R),max(t,T)]
   l,u,q,v=box
   if min(u,h-v)>.04*h or v-u<2*(q-l) or v-u<.4*h:continue
   if max(a['confidence'],b['confidence'])<.8:continue
   d=remap(dict(a,axis_deg=None,confidence=min(a['confidence'],b['confidence']),method='edge_pair',parts=[a['bbox'],b['bbox']]),box)
   if not match(d,out):out.append(d)
 return out
def verify_ring(net,im,out):
 h,w=im.shape[:2]
 if not out or any(d['name'] not in ('cover','circlip') for d in out):return out
 covers=[d for d in out if d['name']=='cover']
 if len(covers)!=1:return out
 c=covers[0];l,t,r,b=c['bbox']
 if c['confidence']>=.8 or (r-l)*(b-t)<.45*w*h:return out
 target=dict(c,name='circlip')
 votes=[]
 for k in (0,2):
  rotated=[]
  for d in _single(net,cv.rotate(im,k),.75):
   x,y,u,v=d['bbox']
   rotated.append(remap(d,[y,h-u,v,h-x] if k==0 else [w-v,x,w-y,u]))
  vote=match(target,rotated)
  if not vote:return out
  votes.append(vote)
 if iou(votes[0]['bbox'],votes[1]['bbox'])<.7:return out
 rest=[d for d in out if d is not c]
 if not match(target,rest):
  rest.append(dict(min(votes,key=lambda d:d['confidence']),method='ring_vote'))
 return rest
class Pilot:
 def __init__(self,version='19'):
  self.new=True
  self.edge=version in ('18','19')
  self.retry=version in ('18','19')
  self.a,self.b=[session(str(Path(__file__).with_name(m+'.onnx'))) for m in ('v11','v'+version)]
 def run(self,im):
  h,w=im.shape[:2];raw=base(self.a,im);out=list(raw);review=[]
  if self.edge:
   for j,d in enumerate(out):
    if 'raw_bbox' in d and d['confidence']>=.9:
     mirrored=[remap(z,[w-u,y,w-x,v]) for z in _single(self.a,cv.flip(im,1),.85) for x,y,u,v in [z['bbox']]]
     full=remap(d,d['raw_bbox']);other=match(full,mirrored)
     if other and iou(full['bbox'],other['bbox'])>.8:
      out[j]=dict(full,method='outer_ring')
  def has(k):return any(d['name']==k for d in raw)
  if has('circlip') and has('bearing'):
   aux=_single(self.b,im,.25)
   for d in raw:
    if d['name']=='circlip' and d['confidence']<.8 and not match(d,aux):
     out.remove(d);review.append(dict(d,action='RECHECK'))
  if h>w and not has('circlip'):
   aux=_single(self.b,im,.3)
   clips=[z for z in aux if z['name']=='circlip']
   if clips:
    mirror=[remap(z,[w-u,y,w-x,v]) for z in _single(self.b,cv.flip(im,1),.5) for x,y,u,v in [z['bbox']]]
    for z in clips:
     m=match(z,mirror)
     if m:
      out.append(dict(m,method='mirror',support=z['confidence']))
      for d in raw:
       if d['name']=='bearing' and not match(d,aux):
        if d in out:out.remove(d)
        if d not in review:review.append(d)
  if h>w and not raw and not out:
   weak=[z for z in _single(self.a,im,.2) if z['name']=='bearing']
   if weak:
    cw=[remap(z,[y,h-u,v,h-x]) for z in _single(self.b,cv.rotate(im,0),.5) for x,y,u,v in [z['bbox']]]
    cc=[remap(z,[w-v,x,w-y,u]) for z in _single(self.b,cv.rotate(im,2),.5) for x,y,u,v in [z['bbox']]]
    primary={}
    for z in weak:
     a,b=match(z,cw),match(z,cc)
     if self.retry and (a is None)!=(b is None) and (a or b)['confidence']>=.75:
      direction=0 if a is None else 2
      if direction not in primary:
       primary[direction]=[remap(d,[y,h-u,v,h-x] if direction==0 else [w-v,x,w-y,u]) for d in _single(self.a,cv.rotate(im,direction),.5) for x,y,u,v in [d['bbox']]]
      recovered=match(z,primary[direction])
      if recovered:
       recovered=dict(recovered,source='primary')
       if a is None:a=recovered
       else:b=recovered
     if a and b and iou(a['bbox'],b['bbox'])>=.6:
      if not match(a,out):out.append(dict(a,method='rotation_retry' if 'primary' in [a.get('source'),b.get('source')] else 'rotation',support=[z['confidence'],b['confidence']]))
     else:review.append(z)
  if self.new and h>w and not has('circlip'):
   candidates=[z for z in aux if z['name'] in ['shaft','bearing'] and z['confidence']>=.6 and not any(q['name']==z['name'] for q in out)]
   if candidates:
    flipped=[remap(z,[w-u,y,w-x,v]) for z in _single(self.b,cv.flip(im,1),.5) for x,y,u,v in [z['bbox']]]
    for z in candidates:
     partner=match(z,flipped)
     if partner and not match(z,out):
      out.append(dict(z,method='mirror',support=partner['confidence']))
  if self.new and len(out)==1 and out[0]["name"]=="shaft" and out[0]["confidence"]<.75:
   if not match(out[0],_single(self.b,im,.5)):
    review.append(out.pop())
  if self.edge and w>h and not out:
   out.extend(edge_shafts(self.a,im))
  if self.retry:
   out=verify_ring(self.a,im,out)
   def area(z):
    x,y,u,v=z['bbox'];return (u-x)*(v-y)
   bearings=sorted([z for z in out if z['name']=='bearing'],key=area)
   if len(bearings)>=3 and area(bearings[0])<median(area(d) for d in bearings)/3 and bearings[0]['confidence']<.85:
    rotated=[remap(z,[y,h-u,v,h-x]) for z in _single(self.a,cv.rotate(im,0),.5) for x,y,u,v in [z['bbox']]]
    if not match(bearings[0],rotated):
     out.remove(bearings[0]);review.append(bearings[0])
  review=[z for z in review if not match(z,out)]
  return dict(baseline=raw,accepted=out,review=[dict(d,action='RECHECK') for d in review])
if __name__=='__main__':
 p=Pilot()
 print(json.dumps({f:p.run(cv.imread(f)) for f in sys.argv[1:]},indent=2))
