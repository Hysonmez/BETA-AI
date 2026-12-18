"""Post-freeze synthetic challenge clips. Independent of model and training code.

Three 12-second clips. Labels derive from the analytic geometry before rendering.
Seed and full sequence are fixed. These cases cannot validate field accuracy.
"""
from pathlib import Path
import numpy as np

N = 60
SEED = 20261218


def scenario(index):
    rng = np.random.default_rng(SEED + index)
    yy, xx = np.mgrid[:192, :160]
    times = np.arange(N) / 5.
    for t in times:
        base = 196 + 12*np.sin(t/3) + 0.10*xx - 0.08*yy
        surface = np.repeat(base[:, :, None], 3, axis=2)
        dry = index == 2
        if dry:
            # Horizontal shadow and a fixed thin mark. No visible water.
            cm = np.nan
            edge = 87 + 24*np.cos(t*.7) + .04*xx
            surface -= 31*np.clip((yy-edge+4)/8, 0, 1)[:, :, None]
            surface[45:47] -= np.array([26, 24, 21])
        else:
            # Ground truth at the centre of the rectified image.
            cm = (4 + .71*t) if index == 0 else (8.4 + .3*np.sin(t*1.3))
            x = xx - 79.5
            edge = 192*(1-cm/16) + .052*x + 2.2*np.sin(.075*x)*np.cos(2*t)
            d = yy - edge
            if index == 0:
                surface -= (d >= 0)[:, :, None]*np.array([18, 12, 6])
                surface -= 44*np.exp(-.5*(d/1.1)**2)[:, :, None]
                surface[:, 98:115] += 21
            else:
                surface -= (d >= 0)[:, :, None]*np.array([39, 27, 15])
                surface += 32*np.exp(-.5*((d+1)/1.55)**2)[:, :, None]
                surface += ((d > -5) & (d < 1))[:, :, None]*rng.uniform(-9, 20, (192,160,1))
                surface[140:142] -= 22
        # Low-frequency illumination and slight column sensor variation.
        surface += rng.normal(0,1.3,(1,160,1))
        yield np.rint(surface).clip(0,255).astype(np.uint8), cm, dry


def build(dest):
    dest.mkdir(exist_ok=True,parents=True)
    for i,name in enumerate(('egik','yansima','golge')):
        frames,labels,dry=zip(*scenario(i))
        np.savez_compressed(dest/(name+'.npz'), rgb=np.stack(frames),
                            t=np.arange(N)/5., span=16., limit=12.,
                            ref_cm=np.array(labels), su_yok=np.array(dry))


if __name__=='__main__':
    build(Path(__file__).resolve().parents[1]/'test-seti'/'ek')
