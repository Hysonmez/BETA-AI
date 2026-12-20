"""Perspektif kamera ile kutu yüzeylerinin en yakın kesişimini hesapla."""
from pathlib import Path
import numpy as np

def render(seed):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:240, :320]
    rays = ((x - 159.5) / 265, (y - 119.5) / 265, np.ones(x.shape))
    z = np.full(x.shape, np.inf)
    rgb = np.zeros((*x.shape, 3))
    floor = rng.uniform(1.10, 1.52)
    far = rng.uniform(3.5, 5.8)
    def box(x0,y0,z0,w,h,d,color,wood=False):
        lo = (x0,y0,z0)
        hi = (x0+w,y0+h,z0+d)
        spans = [np.sort(np.array([a/r,b/r]),axis=0) for a,b,r in zip(lo,hi,rays)]
        starts = np.stack([s[0] for s in spans])
        near = starts.max(0)
        hit = (near>0)&(near<z)&(near<=np.minimum.reduce([s[1] for s in spans]))
        if not hit.any():return
        z[hit]=near[hit]
        X,Y,Z=[r[hit]*near[hit] for r in rays]
        shade=np.array([.74,1.05,.94])[starts.argmax(0)[hit]]*(1-.045*X)
        if wood:
            shade*=.93+.09*np.sin(X*27+np.sin(Z*5))-.15*((X%.31)<.009)
        rgb[hit]=shade[:,None]*color
    box(-5,-4,far,10,7,.1,[225,221,210])
    box(-5,floor,.01,10,.2,7,[186,149,105],True)
    box(-5,floor-3.12,.01,10,.12,7,[245,245,243])
    for x0 in [-1.95,1.85]:box(x0,-4,.01,.1,7,7,[211,217,219])
    box(-1.45,-1,far-.09,1,1.25,.075,[162,204,231])
    box(-1,-1,far-.11,.05,1.25,.03,[249,249,245])
    for i in range(4):
        box(.60,floor-1.92+i*.45,far-.51,1.13,.055,.48,[100,77,57])
        for j in range(6):
            h=rng.uniform(.19,.38)
            box(.65+j*.16,floor-1.92+i*.45-h,far-.47,.12,h,.23,rng.integers(50,225,3))
    a,b=rng.uniform(-1.02,-.35),rng.uniform(1.25,2.45)
    for dx in [.05,1.21]:
        for dz in [.04,.66]:box(a+dx,floor-.69,b+dz,.07,.69,.07,[78,65,49])
    box(a,floor-.77,b,1.34,.08,.8,[178,115,66],True)
    box(a+.47,floor-.98,b+.48,.09,.21,.08,[46,51,56])
    box(a+.13,floor-1.35,b+.45,.78,.42,.055,[44,49,58])
    box(a+.16,floor-1.32,b+.44,.72,.36,.012,[59,104,137])
    box(a+1.04,floor-1.01,b+.15,.13,.24,.13,rng.integers(60,215,3))
    x0=rng.choice([-.87,.46])
    box(x0,floor-.92,1.7,.44,.5,.08,[88,126,107])
    box(x0,floor-.47,1.7,.44,.08,.46,[69,103,92])
    for dx in [0,.38]:box(x0+dx,floor-.4,1.7,.05,.4,.05,[51,55,49])
    assert np.isfinite(z).all()
    return rgb.clip(0,255).astype('uint8'),np.rint(z*1000).astype('uint16')

if __name__=='__main__':
    dest=Path(__file__).resolve().parents[1]/'test-seti'
    dest.mkdir(exist_ok=True)
    scenes=[render(i) for i in range(1207,1231)]
    np.savez_compressed(dest/'oda.npz',rgb=np.stack([x for x,_ in scenes]),mm=np.stack([d for _,d in scenes]))
