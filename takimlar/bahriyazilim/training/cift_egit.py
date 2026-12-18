"""Train solely on synthetic before/after pairs, with no file or session inputs."""
import sys
from pathlib import Path
import argparse
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cift_girdi import channels, pair

H,W=192,160
Y,X=np.mgrid[:H,:W]
def blur(a):
    return (2*a + np.roll(a,1,0) + np.roll(a,-1,0))*.25

def example(g, i):
    u=g.uniform
    dot=i%3!=0
    water=i%7 not in (0,2)
    bg=u(60,230)+u(-.11,.11)*(Y-96)+u(-.11,.11)*(X-80)
    if dot:
        size=int(g.integers(1,5))
        patch=g.random((H//size+1,W//size+1))<u(.08,.45)
        texture=patch.repeat(size,0).repeat(size,1)[:H,:W]*-u(26,130)
        texture=blur(texture) if g.random()<.7 else texture
        bg+=texture
    for _ in range(g.integers(1,4)):
        r=u(6,181)
        band=(abs(Y-r+u(-.025,.025)*X)<u(.7,6))
        bg=np.where(band,bg.mean()+u(-40,48),bg)
    if g.random()<.68:
        rim=u(8,38)+X*u(-.025,.025)
        bg=np.where(Y<rim,bg.mean()+u(-60,30),bg)
        bg+=np.exp(-.5*((Y-rim)/u(1,4))**2)*u(10,45)
    # Horizontal edges and a bright band between the rim and the background.
    if g.random()<.8:
        top=u(7,52)+u(-.025,.025)*X
        bg=np.where(Y<top,bg.mean()+u(-55,5),bg)
        bg=np.where((Y>=top)&(Y<top+u(2,18)),bg.mean()+u(15,62),bg)
    if g.random()<.6:
        bg=np.where(Y>u(168,190),bg.mean()+u(-35,35),bg)
    boundary=u(12,179)+u(-.075,.075)*(X-80)+u(0,2.8)*np.sin(X*u(.02,.08))
    dy=Y-boundary
    base=bg.copy()
    now=bg.copy()
    if water:
        # Refraction moves the submerged pattern and changes its contrast.
        offset=int(g.integers(-17,18))
        changed=np.roll(bg, offset, 0)
        contrast=u(.03,.66) if dot else u(.1,1.)
        tint=u(-42,50)
        changed=bg.mean()+tint+contrast*(changed-bg.mean())
        now=np.where(dy>=0, changed, bg)
        # Meniscus, foam or reflection, either sign and varying widths.
        ridge=u(8,48)*g.choice([-1,1],p=[.28,.72])
        now+=np.exp(-.5*((dy-u(0,1))/u(.45,2.2))**2)*ridge
        if g.random()<.4:
            now+=np.exp(-.5*((dy-u(3,8))/u(.5,1.8))**2)*u(-21,22)
    if g.random()<.38:
        edge=Y-u(12,178)+u(-.1,.1)*(X-80)
        now+=np.clip(edge/u(4,30),0,1)*u(-68,18)
    if g.random()<.35:
        column=np.abs(X-u(0,160))<u(1,18)
        now=np.where(column,now*u(.6,1)+u(-30,80),now)
    # Small residual camera movement after alignment, independent of class.
    shift=g.choice([-2,-1,0,1,2],p=[.08,.22,.40,.22,.08])
    base=base[np.clip(np.arange(H)+shift,0,H-1)]
    if g.random()<.30:
        base=blur(base)
    if g.random()<.46:
        # Fixed highlights may drift in brightness, but are not a waterline.
        now+=(abs(Y-u(0,190))<u(1,5))*u(-21,24)
    now+=u(-14,14)
    if g.random()<.33:
        now,base=blur(now),blur(base)
    if g.random()<.25:
        now=np.roll(now,int(g.integers(-1,2)),axis=1)
    if g.random()<.35:
        exposure=u(.32,.78)
        now*=exposure
        base*=exposure
    def image(a,s):
        return np.rint(a+g.normal(0,s,a.shape)).clip(0,255).astype(np.float32)
    x=pair(channels(image(base,u(.15,1.8))),image(now,u(.4,5)))[0]
    y=np.exp(-.5*((np.arange(H)[:,None]-boundary[0].reshape(10,16).mean(1))/1.5)**2)*water
    return x,y.astype('float32')[None]

def samples(n,seed):
    g=np.random.default_rng(seed)
    for i in range(n):
        yield example(g,i)

if __name__=='__main__':
    import cnn
    p=argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('--n',type=int,default=3000)
    p.add_argument('--epochs',type=int,default=18)
    args=p.parse_args()
    cnn.train(args.n,args.epochs,args.path,source=samples)
