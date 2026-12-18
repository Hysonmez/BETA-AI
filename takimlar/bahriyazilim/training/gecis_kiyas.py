"""Frame-level regression with an additional draw after the sharp edge fix."""
import argparse
from pathlib import Path
from sinir_kiyas import vary, blind, new_scenes, paired, extra, ProfileCNN
from gecis import TransitionCNN
import numpy as np
import hashlib
import time
import json


def alternate():
    """Same blur family for both labels. Use unrelated texture and spatial jitter."""
    rng = np.random.default_rng(2955121)
    y,x = np.indices((192,160))
    for _ in range(96):
        center = rng.uniform(34,158)
        angle = rng.uniform(-.12,.12)
        d = y-center-angle*(x-79.5)+rng.uniform(0.,1.8)*np.sin(x/21)
        gain = rng.uniform(.9,1.1,3)
        base = rng.uniform(115,210)+4*np.cos(x/12)+5*np.sin(y/23)
        texture = rng.normal(0,2.2,base.shape)
        tint = rng.uniform(.55,1.25,3)*rng.uniform(.1,.30)
        noise = rng.normal(0,1.65,(192,160,3))
        edge_shift = rng.uniform(-2,2)
        amplitude = rng.uniform(12,38)
        width = rng.uniform(.7,1.9)
        for wet in (False,True):
            scale = rng.uniform(.5,1.35) if wet else rng.uniform(.9,3.5)
            # Simulate multiple nearby contours viewed through blur.
            edge = sum(np.clip(.5+(d+u*scale)/scale,0,1)*w
                       for u,w in zip((-2,-1,0,1,2),(1,4,6,4,1)))/16
            ridge = np.exp(-.5*((d+edge_shift)/width)**2)
            tex = texture if not wet else texture+edge*(np.roll(texture,3,axis=0)-texture)
            im = (base+tex)[:,:,None]*gain*(1-edge[:,:,None]*tint)
            im += noise-amplitude*ridge[:,:,None]
            yield ('su' if wet else 'golge'),np.rint(im).clip(0,255).astype('uint8'),(
                (192-center)/12 if wet else None)


def evaluate(name, source, net):
    digest = hashlib.sha256()
    start = net.calls
    times = []
    rows = {}
    for group, image, ref in source():
        digest.update(image.tobytes())
        tick = time.perf_counter()
        x,ctx = net.prepare(image)
        z = net.infer(x)
        now = net.decode(z,ctx)[0]
        times.append((time.perf_counter()-tick)*1000)
        before = ProfileCNN.decode(net,z,ctx)[0]
        def status(y):
            if y is None:
                return 0
            if ref is None:
                return 2
            return 1 if abs((1-y/192)*16-ref)<=.5 else 3
        rows.setdefault(group,[]).append([status(before),status(now)])
    if net.calls-start != len(times):
        raise RuntimeError('Çağrı kaybı')
    ms = np.asarray(times)
    return dict(set=name,engine=net.mode,sha256=digest.hexdigest(),calls=len(times),
                versions=['profil_v59','gecis_v59'],tol_cm=.5,rows=rows,
                ms=dict(mean=float(ms.mean()),p95=float(np.percentile(ms,95)),
                        maximum=float(ms.max()),over200=int((ms>200).sum())))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--motor',choices=['cpu','tidl8','both'],default='cpu')
    args = p.parse_args()

    groups = [('varied',vary),('postfreeze',blind),('new53',new_scenes),
              ('paired',paired),('extra54',extra),('repeat54',lambda:extra(71503823)),
              ('new55',lambda:extra(540462863)),('alternate',alternate),
              ('repeat55',lambda:extra(732698501)),
              ('final55',lambda:extra(934794022)),
              ('reserve55',lambda:extra(1912459176))]
    motors = ('tidl8','cpu') if args.motor=='both' else (args.motor,)
    nets = {m:TransitionCNN(m) for m in motors}
    reports = {m:[] for m in motors}
    for k,source in groups:
        # Keep at most one group in memory. Both motors use identical pixels.
        images = list(source())
        for motor in motors:
            report = evaluate(k,lambda:iter(images),nets[motor])
            reports[motor].append(report)
            dest = args.out if len(motors)==1 else args.out.with_suffix('.'+motor+'.json')
            dest.write_text(json.dumps(reports[motor],separators=(',',':'),allow_nan=False)+'\n')
            print(k,motor,report['calls'],report['ms']['over200'],flush=True)
        del images
