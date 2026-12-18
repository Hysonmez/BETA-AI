"""Repeatable perturbations of one public development clip. No extra trials."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from saha import CNN, ROOT, load, predict, metrics
from referans import ReferenceError


def perturb(clip, case):
    x, t, span, limit = clip
    start = np.searchsorted(t, 1.)
    if case == '5hz':
        keep = np.r_[np.arange(0, start, 2), np.arange(start, len(x))]
        return x[keep], t[keep], span, limit
    if case == 'kayip':
        # Drop a non-integer timestamp each second. Keep all integer seconds.
        keep = (t < 1) | (np.rint(t*5).astype(int) % 5 != 2)
        return x[keep], t[keep], span, limit
    out = x.copy()
    if case in ('isik+', 'isik-'):
        delta = 12 if case == 'isik+' else -12
        out[start:] = (x[start:].astype('int16')+delta).clip(0,255)
    elif case in ('y+', 'y-'):
        offset = 2 if case == 'y+' else -2
        out[start:] = x[start:, (np.arange(x.shape[1])-offset).clip(0, x.shape[1]-1)]
    elif case == 'bulanık':
        a = x[start:].astype('uint16')
        b = np.pad(a, ((0,0),(1,1),(0,0),(0,0)), mode='edge')
        out[start:] = (b[:,:-2]+2*b[:,1:-1]+b[:,2:]+2)//4
    elif case != 'normal':
        raise ValueError(case)
    return out, t, span, limit


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    folder = ROOT/'test-seti'/'gercek'
    clip = load(folder/'a3k.npz')
    net = CNN('cpu')
    results = {}
    for case in ('normal', 'isik+', 'isik-', 'y+', 'y-', 'kayip', 'bulanık', '5hz'):
        trial = perturb(clip, case)
        results[case] = {}
        for method in ('v5', 'v57'):
            try:
                rows = predict(trial, net, method)
            except ReferenceError as error:
                if case != '5hz':
                    raise
                result = dict(hata=str(error))
            else:
                labels = json.loads((folder/'cetvel.json').read_text())
                result = metrics(rows, labels, clip[2])
            results[case][method] = result
            print(case, method, *(result.get(k) for k in ('isabet_05cm', 'mae_cm',
                  'ilk_on_uyari_sn','ilk_esik_sn', 'duraklamada_uyari','hata')), flush=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
