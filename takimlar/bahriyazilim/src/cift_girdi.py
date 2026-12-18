"""Reference and current strip features. All input images are rectified 192 x 160."""
import numpy as np

def channels(image):
    a = image.reshape(192,10,16)
    return a.mean(2), np.abs(np.diff(a, axis=2)).mean(2)

def pair(base, now):
    b, q = base
    g, e = channels(now)
    # Strip features use both signs. Keep specular peaks separate from dark edges.
    diff = g-b
    dy = np.diff(g, axis=0, prepend=g[:1])
    residual = np.diff(diff, axis=0, prepend=diff[:1])
    return np.clip(np.stack((q/12,e/12,diff/24,dy/14,residual/14,
                             (g - g.mean(axis=0))/36)), -3, 3).astype(np.float32)[None]
