"""Metered replay. Labels are opened only after the last prediction."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ayarlar import cycles_enabled, VERSION
from algila import CNN
from aqua import Edge, ROOT
from serit import BandSurface
from yuzey import Surface, SurfaceTracker


def load(path):
    with np.load(path, allow_pickle=False) as d:
        images, times = d['rgb'], d['t']
        span, limit = float(d['span']), float(d['limit'])
    if not (images.shape == (len(times), 192, 160, 3) and images.dtype == np.uint8
            and times.ndim == 1 and len(times) > 10 and times[0] == 0
            and np.isfinite(times).all() and (np.diff(times) > 0).all()
            and 0 < limit < span <= 200):
        raise ValueError('Geçersiz kap kaydı')
    return images, times, span, limit


class NoVote:
    """Ablation. Same optical cues, zero CNN support, no network calls."""
    def __init__(self):
        self.calls = 0

    def infer(self, x):
        self.calls += 1
        return np.zeros((1, 1, 192, 10), dtype=np.float32)


def predict(clip, model, method):
    """Use the same observation times, crop, scale and tracker for all methods."""
    images, times, span, limit = clip
    ref = {'v57': BandSurface, 'v5': Surface, 'kenar': Surface}[method]()
    tracker = SurfaceTracker(limit)
    tracker.forecast_cycles = cycles_enabled()
    rows = []
    before = model.calls
    for image, stamp in zip(images, times):
        t = float(stamp)
        if not ref.ready:
            ref.add(image, t)
            continue
        obs = (Edge().measure(image, span) if method == 'kenar'
               else ref.measure(model, image, span, t))
        r = tracker.update(t, *obs)
        rows.append(dict(t=t, cm=r['cm'], durum=r['state'], tahmin_sn=r['eta'],
                         duzeltme_px=ref.info.get('serit_px', 0), kosullu=bool(tracker.conditional)))
    if not rows or model.calls-before != (0 if method == 'kenar' else len(rows)):
        raise RuntimeError('Eksik saha ölçümü')
    return rows


def metrics(rows, labels, span):
    values = {r['t']: r['cm'] for r in rows}
    points = labels['cm']
    if (not points or len({t for t, _ in points}) != len(points)
            or any(t not in values or not 0 <= y <= span for t, y in points)):
        raise ValueError('Cetvel etiketleri benzersiz ve görüntüyle eş zamanlı olmalı')
    errors = [abs(y-values[t]) for t, y in points if values[t] is not None]
    start, end = labels['duraklama_sn']
    lo, hi = labels['esik_araligi_sn']
    if not 0 <= labels['kuru_son_sn'] < start < end < lo <= hi <= rows[-1]['t']:
        raise ValueError('Olay sırası geçersiz')
    pause = [r for r in rows if start <= r['t'] <= end]
    def first(state):
        return next((r['t'] for r in rows if r['durum'] == state), None)
    near = first('near')
    over = first('limit')
    return dict(olcum=len(rows), okuma=sum(r['cm'] is not None for r in rows),
                etiket=len(points), etikette_okuma=len(errors),
                isabet_05cm=sum(err <= .5 for err in errors),
                isabet_03cm=sum(err <= .3+1e-9 for err in errors),
                mae_cm=round(float(np.mean(errors)), 4) if errors else None,
                p95_cm=round(float(np.percentile(errors, 95)), 4) if errors else None,
                duraklama_kare=len(pause),
                duraklamada_uyari=sum(r['durum'] in ('near', 'limit') for r in pause),
                duzeltme_kare=sum(r['duzeltme_px'] > 0 for r in rows),
                ilk_on_uyari_sn=near, ilk_esik_sn=over,
                on_uyari_avansi_sn=None if near is None else [round(t-near, 2) for t in (lo, hi)],
                esik_gecikmesi_sn=None if over is None else [round(over-t, 2) for t in (hi, lo)])


def run(folder, output, model, compare=False):
    path = folder/'a3k.npz'
    clip = load(path)
    methods = ('kenar', 'v5', 'v57') if compare else ('v57',)
    traces = {key: predict(clip, model, key) for key in methods}
    if compare:
        traces['agsiz'] = predict(clip, NoVote(), 'v57')
    source = folder/'cetvel.json'
    labels = json.loads(source.read_text(encoding='utf-8'))
    results = {key: metrics(rows, labels, clip[2]) for key, rows in traces.items()}
    out = dict(surum=VERSION, dongu_tahmini=cycles_enabled(), motor=model.mode, veri='gelistirme', fiziksel_dolum=1,
               sha256={f.name: sha256(f.read_bytes()).hexdigest() for f in (path, source)},
               yontemler=results)
    output.mkdir(exist_ok=True, parents=True)
    for key, rows in traces.items():
        with (output/(key+'.csv')).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output/'saha.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motor', choices=['cpu', 'tidl8'], default='cpu')
    parser.add_argument('--out', type=Path, required=True)
    opts = parser.parse_args()
    print(json.dumps(run(ROOT/'test-seti'/'gercek', opts.out, CNN(opts.motor), True), indent=2))
