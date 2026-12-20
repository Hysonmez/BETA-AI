import cv2 as cv, numpy as np
sources={'s59_v1_kare_0005':10,'mont12_Bearing_(49325506203)':5,'son_122':10,'son_036':10,'v2_kare_0184':10}
def augment(src,r,p,i):
 im=cv.imread(str(src/'images/train'/p));H,W=im.shape[:2]
 boxes=[list(map(float,l.split()[1:])) for l in (src/'labels/train'/p.with_suffix('.txt')).read_text().splitlines() if l.startswith('1 ')]
 x,y,w,h=boxes[i%len(boxes)]
 roi=im[round(H*(y-h/2)):round(H*(y+h/2)),round(W*(x-w/2)):round(W*(x+w/2))]
 gen=np.random.default_rng(719+53*i+list(sources).index(p.stem))
 width=int(gen.integers(150,232));height=round(width*gen.uniform(.57,.94))
 left=int(gen.integers(20,341-width));top=int(gen.integers(120,480-height))
 bg=cv.resize(cv.resize(im,(3,5),interpolation=cv.INTER_AREA),(360,600),interpolation=cv.INTER_CUBIC)
 bg=cv.cvtColor(bg,cv.COLOR_BGR2GRAY)
 patch=cv.cvtColor(cv.resize(roi,(width,height)),cv.COLOR_BGR2GRAY)
 canvas=bg.astype('float32')
 yy,xx=np.ogrid[-1:1:height*1j,-1:1:width*1j]
 alpha=np.clip((1.05-xx*xx-yy*yy)*10,0,1)
 view=canvas[top:top+height,left:left+width]
 view[:]=alpha*patch+(1-alpha)*view
 img=np.clip(canvas+gen.normal(0,3,canvas.shape),0,255).astype('uint8')
 name=p.stem+'_'+str(i)
 assert cv.imwrite(str(r/'images/train'/(name+p.suffix)),img)
 (r/'labels/train'/(name+'.txt')).write_text(f'1 {(left+width/2)/360} {(top+height/2)/600} {width/360} {height/600}\n')
