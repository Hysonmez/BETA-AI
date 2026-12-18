"""End-to-end synthetic RGB stress cases, using the same detector for both trackers."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from aqua import Detector
from dogrulama import BoundaryTracker


class Cyclic(BoundaryTracker):
    forecast_cycles = True


def rgb(t, level, wave):
    # 16 cm window. No numeric labels are passed to the detector.
    x, y = np.arange(160)[None, :], np.arange(192)[:, None]
    gradient = 211 + x//23 + y//28
    image = np.repeat(gradient[:, :, None], 3, axis=2)
    line = 192-12*level + 1.3*np.sin(.06*x + 2*t)
    if wave:
        line += 5*np.sin(2*math.pi*t/1.4+.006*x)
    image[y >= line] -= [90, 43, 19]
    image[abs(y-line) < 1] -= 19
    image[:, 125:132] += 10
    return image.astype('uint8')


def run(model):
    scenarios = [
        ('dalga_dolum', 36, True, lambda t: 3+.3*t),
        ('dalga_sabit', 36, True, lambda t: 9.8),
        ('aralikli', 86, False, lambda t: 3+t//10+min(t%10,2)/2),
        ('iki_dolum_sonra_dur', 45, False, lambda t: 8+min(2,t//10+min(t%10,2)/2)),
        ('iptal', 92, False, lambda t: 3+min(8,t//10+min(t%10,2)/2)),
    ]
    result = {}
    for name, length, wave, level in scenarios:
        trackers = (BoundaryTracker(12), Cyclic(12))
        traces = ([], [])
        before = model.calls
        for i in range(length*5):
            t = i/5
            obs = model.measure(rgb(t, level(t), wave), 16)
            for tracker, trace in zip(trackers, traces):
                r = tracker.update(t, *obs)
                trace.append(dict(r, kosullu=tracker.conditional))
        if model.calls-before != length*5:
            raise RuntimeError('Eksik ağ çağrısı')
        cross = next((i/5 for i in range(length*5) if level(i/5) >= 12), None)
        record = dict(kare=length*5, hedef=cross)
        for key, trace in zip(('surekli', 'dongu'), traces):
            warnings = [r['t'] for r in trace if r['state']=='near']
            record[key] = dict(kosullu_kare=sum(r['kosullu'] for r in trace),
                               ilk=warnings[0] if warnings else None,
                               son=warnings[-1] if warnings else None,
                               avans=round(cross-warnings[0], 2) if cross and warnings else None,
                               olcum=sum(r['cm'] is not None for r in trace),
                               esik=next((r['t'] for r in trace if r['state']=='limit'), None))
        result[name] = record
    from ayarlar import VERSION
    return dict(surum=VERSION, motor=model.mode, deneyler=result)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--motor', default='cpu', choices=('cpu', 'tidl8'))
    p.add_argument('--out', type=Path, required=True)
    opts = p.parse_args()
    result = run(Detector(opts.motor))
    opts.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(result))
