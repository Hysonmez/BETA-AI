"""Re-run the 640 V5.2 stress frames and 448 further scenes at fixed settings."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from optik_kiyas import vary, blind, OpticalCNN
from renk import CastCNN


def new_scenes():
    """Independent draws of warm/cool casts and liquids. All are synthetic."""
    rng = np.random.default_rng(5048813)
    y, x = np.indices((192, 160))
    for group in ('sicak_golge', 'soguk_golge', 'bulanik_su', 'parlak_su'):
        for _ in range(64):
            height = rng.uniform(31, 161)
            d = y - height - (x-79.5)*rng.uniform(-.11, .11)
            d += rng.uniform(0, 1.7)*np.sin(x/19)
            bg = rng.uniform(125, 205) + 8*np.sin((y+x)/31) + 5*np.cos(x/23)
            image = bg[:, :, None] * rng.uniform(.91, 1.08, 3)
            boundary = np.exp(-.5*((d-rng.uniform(-2, 2))/rng.uniform(.7, 2.1))**2)
            if group.endswith('golge'):
                ref = None
                channels = np.array([.63, .95, 1.31])
                if group == 'soguk_golge':
                    channels = channels[::-1]
                # Mix sharp and soft edges with a displaced, dark rim.
                transition = .5 + np.arctan(d/rng.uniform(.35, 3.4))/np.pi
                image *= 1-transition[:, :, None]*rng.uniform(.10, .31)*channels
                image -= boundary[:, :, None]*rng.uniform(8, 44)
            else:
                ref = (192-height)/12
                transition = .5 + .5*np.tanh(d/rng.uniform(.3, 2.2))
                channels = np.array([1., rng.uniform(.6, .9), rng.uniform(.38, .78)])
                image -= transition[:, :, None]*rng.uniform(13, 55)*channels
                amp = rng.uniform(15, 48)
                image += boundary[:, :, None]*(amp if group == 'parlak_su' else -amp)
            image += rng.normal(0, rng.uniform(.4, 3.2), image.shape)
            yield group, np.rint(image).clip(0, 255).astype('uint8'), ref


def paired():
    """96 pairs with identical colour attenuation, tilt, noise and dark ridge."""
    rng = np.random.default_rng(168319)
    y, x = np.indices((192, 160))
    for i in range(96):
        row = rng.uniform(27, 165)
        d = y - row - rng.uniform(-.12, .12)*(x-79.5)
        bg = rng.uniform(116, 211) + 6*np.cos(x/22) - .028*y
        gain = rng.uniform(.90, 1.10, 3)
        diff = rng.uniform(.08, .30)*rng.uniform(.60, 1.35, 3)
        img = bg[:, :, None]*gain
        img += rng.normal(0, rng.uniform(.3, 2.2), img.shape)
        ridge = rng.uniform(10, 38)*np.exp(-.5*((d+rng.uniform(-2, 2))/1.5)**2)
        for kind, width, truth in [('es_golge', rng.uniform(1.1, 6), None),
                                   ('es_su', rng.uniform(.18, 1.15), (192-row)/12)]:
            # Deliberately overlap sharp shadows and slightly blurred water.
            edge = .5+.5*np.tanh(d/width)
            a = img*(1-edge[:, :, None]*diff)-ridge[:, :, None]
            yield kind, np.rint(a).clip(0, 255).astype('uint8'), truth


def evaluate(name, source, mode):
    images = list(source)
    digest = hashlib.sha256()
    for _, img, _ in images:
        digest.update(img.tobytes())
    report = dict(set=name, tol_cm=.5, sha256=digest.hexdigest(), engine=mode)
    for version, cls in [('v52', OpticalCNN), ('v53', CastCNN)]:
        net = cls(mode)
        groups = {}
        for kind, img, ref in images:
            v, _, reason = net.measure(img, 16)
            stat = groups.setdefault(kind, dict(frames=0, visible=0, read=0, hits=0, false_read=0))
            stat['frames'] += 1
            stat['visible'] += int(ref is not None)
            stat['read'] += int(v is not None)
            if v is not None:
                if ref is None:
                    stat['false_read'] += 1
                elif abs(v-ref) <= .5:
                    stat['hits'] += 1
        if net.calls != len(images):
            raise RuntimeError('Çağrı sayısı uyuşmuyor')
        report[version] = dict(calls=net.calls, groups=groups)
        del net
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--motor', choices=['cpu', 'tidl8'], default='cpu')
    args = p.parse_args()
    reports = [evaluate(name, source(), args.motor) for name, source in
               [('varied', vary), ('postfreeze', blind), ('new53', new_scenes), ('paired', paired)]]
    args.out.write_text(json.dumps(reports, indent=2, allow_nan=False)+'\n')
