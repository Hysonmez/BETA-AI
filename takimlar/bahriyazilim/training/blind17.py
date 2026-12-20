"""V1.7 out-of-sample sources, with no model inference or automatic download.

Build with --build CACHE --previous V16_RAW --out NEW_DIR. Normal replay only
reads the bundled motion windows. Never present the entire g array to a model:
at slot j a single request may use g[i, j:j+20] and no labels.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/blind17'
DOC = ROOT / 'docs/v17/blind'
SEA = 'seafar'
LAKE = 'canoe17'
GROUPS = (SEA, LAKE)
OFFSET = 162_000_000
CANOE = {
    '20-18-07': (197642797, '3c405da475a93455b870f41acbe455cce1baa777887ca24d4e544a25b8f30fcb'),
    '21-14-08': (165428977, 'a5f612ee1d97ac86c9a0e0b242b11c6ca8aa137c473b3e9aab665fdc1a1326b3'),
}
DOI = '10.5281/zenodo.6557994'
ZENODO = 'https://zenodo.org/api/records/6557994'
SEAHASH = '53eb8f8b07689b07dfd739c7bb7564a90e9e33bc26543de0d30959fde634bcfd'
FIELDS = ('roll_rate_rad_min', 'pitch_rate_rad_min', 'yaw_rate_rad_min')
KEYS = {SEA: ('seafar',), LAKE: tuple('tail-'+x for x in CANOE)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def seafar_windows(ms, rad_per_min):
    """Fixed clock grid. Reject any window containing missing or ambiguous times."""
    ms = np.asarray(ms)
    rates = np.asarray(rad_per_min, dtype=np.float64)
    if (ms.ndim != 1 or not np.issubdtype(ms.dtype, np.integer) or len(ms) < 31
            or rates.shape != (len(ms), 3) or not np.isfinite(rates).all()
            or (np.diff(ms) < 0).any() or ((ms - ms[0]) % 100).any()):
        raise ValueError('invalid angular rate or clock')
    ticks = (ms - ms[0]) // 100
    starts = np.arange(0, ticks[-1] - 29, 50, dtype=np.int64)
    wanted = starts[:, None] + np.arange(31)
    lo = np.searchsorted(ticks, wanted, side='left')
    hi = np.searchsorted(ticks, wanted, side='right')
    valid = (hi - lo == 1).all(axis=1)
    if not valid.any():
        raise ValueError('no complete 10 Hz windows')
    v = np.rad2deg(rates[lo[valid]]) / 60.
    return dict(ix=starts[valid] + 19, g=v[:, :29].astype('<f4'),
                y=np.linalg.norm(v, axis=2).astype('<f4'),
                t=(ticks[lo[valid]] - starts[valid, None]) / 10.), int((~valid).sum())


def build_seafar(cache, out):
    rec = json.loads((cache / 'zen.json').read_text(encoding='utf-8'))
    meta, f = rec['metadata'], rec['files'][0]
    raw = (cache / 'seafar.json').read_bytes()
    if (rec['doi'] != DOI or meta['access_right'] != 'open'
            or meta['license']['id'] != 'cc-by-4.0'
            or f['key'] != 'cleaned_imu_gps_data.json' or f['size'] != len(raw)
            or digest(raw) != SEAHASH or not all(k in meta['description'] for k in FIELDS)
            or 'md5:'+hashlib.md5(raw, usedforsecurity=False).hexdigest() != f['checksum']):
        raise ValueError('source, license or checksum changed')
    rows = json.loads(raw)
    if list(rows) != list(map(str, range(143318))):
        raise ValueError('unexpected source order')
    ms = np.array([r['datetime'] for r in rows.values()])
    rates = np.array([[r[k] for k in FIELDS] for r in rows.values()])
    a, skipped = seafar_windows(ms, rates)
    np.savez_compressed(out/'seafar.npz', **a)
    return dict(group=SEA, key='seafar', record=ZENODO, doi=DOI, title=meta['title'],
                author=meta['creators'][0]['name'], fields=list(FIELDS), unit='rad/min',
                url=ZENODO+'/files/'+f['key']+'/content', bytes=len(raw), sha256=SEAHASH,
                published_checksum=f['checksum'], rows=len(ms),
                duplicates=int((np.diff(ms) == 0).sum()), gaps=int((np.diff(ms) > 100).sum()),
                n=len(a['ix']), excluded=skipped, median_dt=float(np.median(np.diff(ms))/1000))


def build_tail(cache, previous, out, key):
    from .cuts14 import save
    total, sha = CANOE[key]
    url = f'https://canoe-data.s3.amazonaws.com/canoe-2025-08-{key}/imu/imu.csv'
    raw = (cache / (key+'.raw')).read_bytes()
    headers = (cache / (key+'.hdr')).read_text().lower()
    marker = f'content-range: bytes {OFFSET}-{total-1}/{total}'
    if len(raw) + OFFSET != total or digest(raw) != sha or marker not in headers:
        raise ValueError('unexpected CANOE range')
    old = (previous / f'fast-{key}.raw').read_bytes()
    prior = json.loads((ROOT / 'docs/v16/fast/cuts.json').read_text())
    exact = next(x for x in prior if x['key'] == key and x.get('offset') == 142_000_000)
    if digest(old) != exact['sha256'] or exact['offset'] + len(old) != 160_000_000:
        raise ValueError('invalid previous range')
    x = np.loadtxt(raw.splitlines()[1:-1], delimiter=',', usecols=(0, 1, 2, 3))
    gap = (x[0, 0] - float(old.splitlines()[-2].split(b',')[0]))/1.e6
    g = np.rad2deg(x[:, 1:])
    if (not np.isfinite(x).all() or gap < 20
            or np.max(np.abs(g * 131.072 - np.round(g * 131.072))) > 1e-5):
        raise ValueError('clock gap or gyro unit consistency')
    name = 'tail-'+key
    info = dict(group=LAKE, key=name, url=url, offset=OFFSET, bytes=len(raw), sha256=sha,
                gap_s=float(gap), rows=len(x), unit='rad/s assumed')
    return save(out, name, (x[:, 0]-x[0, 0])/1.e6, g, info)


def build(cache, previous, out):
    if previous is None:
        raise ValueError('previous raw files required for gap check')
    out.mkdir(parents=True, exist_ok=False)
    entries = [build_seafar(cache, out)]
    entries.extend(build_tail(cache, previous, out, k) for k in CANOE)
    for r in entries:
        r.update(license='CC BY 4.0', npz_sha256=digest((out/(r['key']+'.npz')).read_bytes()))
    (out/'sources.json').write_text(json.dumps(entries, indent=2, allow_nan=False)+'\n')


def streams(group=None, folder=DATA):
    """Replay arrays in the same (key, ix, g, y, t) format as training.replay16."""
    if group is not None and group not in GROUPS:
        raise ValueError('unknown test group')
    entries = json.loads((folder/'sources.json').read_text())
    if [(v['group'], v['key']) for v in entries] != [(k, j) for k in GROUPS for j in KEYS[k]]:
        raise ValueError('incomplete or reordered set')
    for e in entries:
        if group is not None and e['group'] != group:
            continue
        k, n = e['key'], e['n']
        raw = (folder/(k+'.npz')).read_bytes()
        if digest(raw) != e['npz_sha256'] or e['license'] != 'CC BY 4.0':
            raise ValueError('source mismatch')
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            if set(f.files) != {'ix', 'g', 'y', 't'}:
                raise ValueError('unexpected fields')
            ix, g, y, t = (f[key] for key in ('ix', 'g', 'y', 't'))
        if (not n or ix.shape != (n,) or g.shape != (n,29,3) or y.shape != (n,31)
                or y.shape != t.shape or np.any(np.diff(ix) < 50) or np.any(ix % 50 != 19)
                or np.any(y < 0) or np.any(np.abs(np.diff(t)-.1) > .061)
                or not all(np.isfinite(v).all() for v in (g, y, t))):
            raise ValueError('invalid windows')
        yield k, ix, g, y[:, 21:], t[:, 21:]-t[:, 21:22]


datasets = streams
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path)
    parser.add_argument('--previous', type=Path)
    parser.add_argument('--out', type=Path, default=DATA)
    args = parser.parse_args()
    if args.build is not None:
        build(args.build, args.previous, args.out)
    for name, ids, *_ in streams(folder=args.out):
        print(name, len(ids), 'verified')
