from PIL import Image
def sample(src,r,p,i):
 # Eğitim veri artırması. Kaynaklar değişmez.
 k=3 if 'circlip' in p.name or p.name in ['mavi.png','metal.png','ahsap.png','gri.png'] else 4
 lines=[list(map(float,s.split())) for s in (src/'labels/train'/p.with_suffix('.txt')).read_text().splitlines()]
 with Image.open(src/'images/train'/p) as im:
  W,H=im.size
  _,x,y,w,h=next(b for b in lines if b[0]==k)
  factor=[1.11,1.23,1.34][i%3]
  L,T,R,B=round(W*(x-w*factor/2)),round(H*(y-h*factor/2)),round(W*(x+w*factor/2)),round(H*(y+h*factor/2))
  for c,u,v,a,b in lines:
   if c==k:continue
   l,t,q,s=W*(u-a/2),H*(v-b/2),W*(u+a/2),H*(v+b/2)
   if max(T,t)<min(B,s):
    if q<=W*(x-w/2):L=max(L,round(q))
    if l>=W*(x+w/2):R=min(R,round(l))
   if max(L,l)<min(R,q):
    if s<=H*(y-h/2):T=max(T,round(s))
    if t>=H*(y+h/2):B=min(B,round(t))
  L,T,R,B=max(0,L),max(0,T),min(R,W),min(B,H)
  X,Y,A,D=(x*W-L)/(R-L),(y*H-T)/(B-T),w*W/(R-L),h*H/(B-T)
  assert min(X-A/2,Y-D/2,1-X-A/2,1-Y-D/2)>-1e-6,p
  stem=p.stem+'_'+str(i)
  im.crop((L,T,R,B)).save(r/'images/train'/(stem+p.suffix))
  (r/'labels/train'/(stem+'.txt')).write_text(f'{k} {X} {Y} {A} {D}\n')
