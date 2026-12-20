"""Rebuild the two longest fixed CANOE excerpts as continuous position-free 10 Hz inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def generate(cache, out):
    out.mkdir(parents=True, exist_ok=False)
    for entry in json.loads((ROOT/'data/onay/sources.json').read_text()):
        if entry['start'] != 84000000:
            continue
        name = entry['name']+'.npz'
        buf = (cache/(entry['name']+'.csv')).read_bytes()
        if hashlib.sha256(buf).hexdigest() != entry['sha256']:
            raise ValueError('source digest')
        raw = np.loadtxt(buf.splitlines()[1:-1], delimiter=',', usecols=(0,1,2,3))
        n = len(raw)//10
        t = (raw[:n*10, 0]-raw[0,0])/1e6
        if not np.isfinite(raw).all() or (np.diff(t)<=0).any() or (np.diff(t)>.04).any():
            raise ValueError('broken source')
        z = np.rad2deg(raw[:n*10, 1:]).reshape(n, 10, 3)
        g = z.mean(1).astype('f')
        rms = np.sqrt((z*z).sum(2).mean(1)).astype('f')
        with np.load(ROOT/'data/onay'/name, allow_pickle=False) as a:
            k = (a['ix']-19)[:,None]
            np.testing.assert_array_equal(g[k+np.arange(29)], a['g'])
            np.testing.assert_array_equal(rms[k+np.arange(31)], a['y'])
        np.savez_compressed(out/name, t=t[9::10], g=g, rms=rms)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('cache',type=Path)
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    generate(args.cache, args.out)
