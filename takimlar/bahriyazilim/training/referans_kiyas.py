"""Paired development study. Both trackers see the same frames and CNN output."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from algila import CNN, locate
from girdi import tensor
from olay import events
from prova import load
from referans import EmptyReference, COUNT
from takip import Tracker


def scenes():
    y = np.arange(192)[:, None, None]
    for name, line, water in [('sabit_bant', 35, False), ('sabit_golge', 40, False),
                              ('ince_iz', 36, False), ('renkli_kenar', 44, False),
                              ('iz_dolum', 60, True), ('renkli_dolum', 44, True),
                              ('zayif_dolum', None, True), ('yeni_iz', None, False),
                              ('kayan_iz', None, False), ('duz_dolum', None, True), ('bant_dolum', 40, True),
                              ('golge_dolum', 90, True), ('durgun_su', None, True),
                              ('yeni_golge', None, False), ('hareketli_golge', None, False)]:
        g = np.random.default_rng(1248)
        frames, labels = [], []
        for i in range(100):
            a = 196 + 3*np.sin(i/7) + g.normal(0, 2, (192, 160, 3))
            if line:
                if name.startswith('renkli'):
                    a -= (y >= line)*[34, 22, 10]
                elif 'iz' in name:
                    a -= 32*((y >= line) & (y < line+2))
                elif 'bant' in name:
                    a -= 60 * (abs(y-line) < 5)
                else:
                    a -= 35 * (y >= line)
            level = None
            if i >= 20:
                if water:
                    level = 8 if name == 'durgun_su' else min(14, 3+(i-20)*.16)
                    q = y - round((1-level/16)*192)
                    if name == 'zayif_dolum':
                        a -= (q >= 0)*4 + 7*np.exp(-.5*q*q)
                    else:
                        a -= (q >= 0)*[47, 24, 10] + 35*np.exp(-.5*q*q)
                elif name in ('yeni_iz', 'kayan_iz'):
                    pos = 36 if name == 'yeni_iz' else 164-2*(i-20)
                    a -= 32*((y >= pos) & (y < pos+2))
                elif name == 'yeni_golge':
                    a -= 35*(y >= 40)
                elif name == 'hareketli_golge':
                    a -= 35*(y >= 164-2*(i-20))
            labels.append(np.nan if level is None else level)
            frames.append(a.clip(0, 255).astype('uint8'))
        yield name, (np.stack(frames), np.arange(100)/5, np.array(labels), 16., 12., np.isnan(labels))


def development(path):
    with np.load(path, allow_pickle=False) as d:
        if 'bolum' not in d or str(d['bolum']) != 'gelistirme':
            raise ValueError('Yalnız geliştirme kaydı kullanın')
    clip = load(path, with_dry=True)
    if len(clip[0]) <= COUNT or not clip[-1][:COUNT].all():
        raise ValueError('Başlangıçtaki 10 kareyi kontrol edip Su yok olarak etiketleyin')
    return clip


def metrics(rows, limit):
    dry = [r for r in rows if r['su_yok']]
    wet = [r for r in rows if r['referans_cm'] is not None]
    errs = [abs(r['cm']-r['referans_cm']) for r in wet if r['cm'] is not None]
    return dict(bos=len(dry), yanlis_okuma=sum(r['cm'] is not None for r in dry),
                gorunur=len(wet), okundu=len(errs), isabet=sum(e <= .5 for e in errs),
                mae_cm=round(sum(errs)/len(errs), 4) if errs else None, olay=events(rows, limit))


def compare(model, clip):
    images, ts, labels, span, limit, dry = clip
    ref = EmptyReference()
    for image, t in zip(images[:COUNT], ts[:COUNT]):
        ref.add(image, float(t))
    tracks = [Tracker(limit), Tracker(limit)]
    rows = [[], []]
    times = []
    for i in range(COUNT, len(images)):
        x = tensor(images[i])
        z = model.infer(x)
        y, p, msg = locate(z)
        raw = (None if y is None else float((1-y/192)*span), p, msg)
        start = time.perf_counter_ns()
        filtered = ref.locate(x, z, span)
        times.append((time.perf_counter_ns()-start)/1e6)
        for k, value in enumerate((raw, filtered)):
            r = tracks[k].update(float(ts[i]), *value)
            r.update(referans_cm=float(labels[i]) if np.isfinite(labels[i]) else None,
                     su_yok=bool(dry[i]))
            rows[k].append(r)
    return dict(kapali=metrics(rows[0], limit), acik=metrics(rows[1], limit),
                secim_ms=round(float(np.mean(times)), 4))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--motor', choices=['cpu', 'tidl8', 'tidl16'], default='cpu')
    p.add_argument('--kayit', type=Path)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    clips = [(args.kayit.stem, development(args.kayit))] if args.kayit else scenes()
    model = CNN(args.motor)
    results = {name: compare(model, clip) for name, clip in clips}
    report = dict(motor=model.mode, kaynak='gelistirme' if args.kayit else 'yapay',
                  kalibrasyon=COUNT, cagrilar=model.calls, sonuclar=results)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(text+'\n')
    else:
        print(text)
