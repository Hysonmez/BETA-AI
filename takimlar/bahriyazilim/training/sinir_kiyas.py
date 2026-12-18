"""Matched 5.2/5.3/5.4 decisions from one shared CNN inference per frame."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from renk_kiyas import vary, blind, new_scenes, paired, OpticalCNN, CastCNN
from sinir import ProfileCNN


def extra(seed=54693019):
    """The first draw is development data. Reserve a second random draw."""
    rng = np.random.default_rng(seed)
    y,x = np.indices((192,160))
    for group in ('golge','bulanik','parlak'):
        for _ in range(96):
            center = rng.uniform(27,165)
            ref = None if group=='golge' else (192-center)/12
            d = y-center-rng.uniform(-.13,.13)*(x-80)-rng.uniform(0,1.5)*np.sin(x/17)
            base = rng.uniform(125,203)+7*np.cos((x-y)/46)+4*np.sin(x/6.)
            texture = rng.normal(0,rng.uniform(.5,3),(192,160,3))
            rgb = base[:,:,None]*rng.uniform(.88,1.12,3)+texture
            tint = rng.uniform(.52,1.38,3)*rng.uniform(.09,.28)
            width = rng.uniform(.35,4.7 if ref is None else 1.65)
            edge = .5+np.arctan(d/width)/np.pi if ref is None else .5+.5*np.tanh(d/width)
            rgb *= 1-edge[:,:,None]*tint
            band = np.exp(-.5*((d+rng.uniform(-2.8,2.8))/rng.uniform(.65,2.1))**2)
            rgb += (1 if group=='parlak' else -1)*band[:,:,None]*rng.uniform(11,46)
            rgb += rng.normal(0,rng.uniform(.3,2.7),rgb.shape)
            rgb = 255*(np.clip(rgb/255,0,1)**rng.uniform(.8,1.25))
            yield group,np.rint(rgb).astype('uint8'),ref


def evaluate(name, source, net):
    start = net.calls
    versions = ('v52','v53','v54')
    digest = hashlib.sha256()
    rows = {}
    times = []
    for kind, image, ref in source():
        digest.update(image.tobytes())
        tick = time.perf_counter()
        x, context = net.prepare(image)
        z = net.infer(x)
        v54 = net.decode(z,context)[0]
        times.append((time.perf_counter()-tick)*1000)
        v53 = CastCNN.decode(net,z,context)[0]
        v52 = OpticalCNN.decode(net,z,context[0])[0]
        # One status per frame, preserving the exact recovery/loss sets.
        # 0 withheld, 1 hit, 2 false dry reading, 3 outside tolerance.
        def status(y):
            if y is None:
                return 0
            if ref is None:
                return 2
            return 1 if abs((1-y/192)*16-ref)<=.5 else 3
        rows.setdefault(kind,[]).append([status(y) for y in (v52,v53,v54)])
    if net.calls-start!=len(times):
        raise RuntimeError('Çağrı kaybı')
    ms = np.asarray(times)
    return dict(set=name,engine=net.mode,sha256=digest.hexdigest(),calls=len(times),
                versions=versions,tol_cm=.5,rows=rows,
                ms=dict(mean=float(ms.mean()),p95=float(np.percentile(ms,95)),
                        maximum=float(ms.max()),over200=int((ms>200).sum())))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--motor',choices=['cpu','tidl8'],default='cpu')
    args=p.parse_args()
    net=ProfileCNN(args.motor)
    data=[evaluate(k,f,net) for k,f in [('varied',vary),('postfreeze',blind),
          ('new53',new_scenes),('paired',paired),('extra54',extra),('repeat54',lambda:extra(71503823))]]
    args.out.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
